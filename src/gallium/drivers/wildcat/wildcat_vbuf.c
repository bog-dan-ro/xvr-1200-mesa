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
 *    x_ndc = 2 * x_win / map_width - 1
 *    z_ndc = 2 * z_win - 1
 *    y_ndc = 1 - 2 * y_win / map_height             viewport flips y
 *    y_ndc = 2 * (y_win + y_off) / map_height - 1   when it does not
 *
 * map_width, map_height and y_off come from struct wildcat_vbuf_map, which says
 * where the GL framebuffer sits inside the one render target the kernel binds.
 * For a framebuffer that IS the scanout they are the framebuffer's own size and
 * zero, which is the original form; for a smaller one they place it 1:1 in a
 * sub-rectangle.  See that struct for why.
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

#include <limits.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "draw/draw_context.h"
#include "draw/draw_pipe.h"
#include "draw/draw_private.h"
#include "draw/draw_vbuf.h"
#include "draw/draw_vertex.h"
/*
 * Mesa 26.2 passes the draw context to run_linear() explicitly and dropped
 * draw_vertex_shader::draw.  Same hook either way; only the prototype moved.
 * WILDCAT_DRAW_RUN_LINEAR_TAKES_CTX is set by meson from the mesa version.
 */
#ifdef WILDCAT_DRAW_RUN_LINEAR_TAKES_CTX
#define WC_DRAW_RUN_LINEAR_CTX_PARM        struct draw_context *,
#define WC_DRAW_RUN_LINEAR_CTX_PARM_NAMED  struct draw_context *draw,
#define WC_DRAW_RUN_LINEAR_CTX_ARG         draw,
#define WC_DRAW_RASTERIZER(shader)         (draw)->rasterizer
#else
#define WC_DRAW_RUN_LINEAR_CTX_PARM
#define WC_DRAW_RUN_LINEAR_CTX_PARM_NAMED
#define WC_DRAW_RUN_LINEAR_CTX_ARG
#define WC_DRAW_RASTERIZER(shader)         (shader)->draw->rasterizer
#endif

/* draw_vs.h defines struct draw_vertex_shader, whose run_linear() is what the
 * hardware-T&L matrix probe evaluates.  See the HWTL section below. */
#include "draw/draw_vs.h"
#include "pipe/p_shader_tokens.h"
#include "softpipe/sp_context.h"
#include "softpipe/sp_screen.h"
#include "softpipe/sp_query.h"
#include "softpipe/sp_state.h"
#include "softpipe/sp_tile_cache.h"
#include "tgsi/tgsi_dump.h"
#include "tgsi/tgsi_parse.h"
#include "compiler/nir/nir.h"
#include "compiler/shader_enums.h"
#include "mesa/program/prog_statevars.h"
#include "mesa/main/config.h"
/* softpipe_resource(): its `timestamp` field is the write counter the resident
 * texture cache keys on.  Softpipe bumps it in transfer_unmap for every
 * PIPE_MAP_WRITE and uses it for the same purpose -- expiring its tile caches. */
#include "softpipe/sp_texture.h"
#include "util/blend.h"
#include "util/log.h"
#include "util/simple_mtx.h"
#include "util/u_call_once.h"
#include "util/u_debug.h"
#include "util/u_inlines.h"
#include "util/os_time.h"
#include "util/u_endian.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_memset.h"
#include "util/u_prim.h"
#include "util/format/u_format.h"
#include "util/u_pack_color.h"
#include "util/u_surface.h"
#include "util/rounding.h"

#include "wildcat_cs.h"
#include "wildcat_fence.h"
#include "wildcat_screen.h"
#include "wildcat_vbuf.h"

struct wildcat_vbuf_render;
static struct wildcat_vbuf_render *
wildcat_vbuf_from_pipe(struct pipe_context *pipe);
struct pipe_resource *
wildcat_front_read_hint(struct pipe_context *pipe,
                        struct pipe_resource *resource);
bool
wildcat_copy_depth_pixels(struct pipe_context *pipe,
                          const struct pipe_blit_info *info);
bool
wildcat_copy_zoom_overlap(struct pipe_context *pipe,
                          const struct pipe_blit_info *info);
bool
wildcat_copy_negative_pixels(struct pipe_context *pipe,
                             const struct pipe_blit_info *info);
bool
wildcat_draw_depth_pixels(struct pipe_context *pipe,
                          struct pipe_resource *pixels,
                          int x, int y, unsigned width, unsigned height);
bool
wildcat_copy_stencil_pixels(struct pipe_context *pipe,
                            const struct pipe_blit_info *info);
bool
wildcat_draw_stencil_pixels(struct pipe_context *pipe,
                            int x, int y, unsigned width, unsigned height,
                            const uint32_t *pixels);

static thread_local struct pipe_resource *wildcat_front_read_resource;

/* Called by st_ReadPixels only while that GL operation is active.  The
 * identity prevents unrelated display siblings from reading the glass. */
struct pipe_resource *
wildcat_front_read_hint(struct pipe_context *pipe, struct pipe_resource *resource)
{
   struct pipe_resource *previous = wildcat_front_read_resource;

   if (wildcat_vbuf_from_pipe(pipe))
      wildcat_front_read_resource = resource;
   return previous;
}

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
 * (docs/15-testing-and-instruments.md section 15.11).  Keeping the working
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

/* Deferred colour clears, one slot per colour resource; see struct
 * wildcat_shadow_clear. */
#define WILDCAT_SHADOW_CLEAR_SLOTS 4u

/*
 * Hardware-T&L probe geometry.  Fixed-function GL 1.x uses position, colour,
 * normal and up to two texture coordinates, so eight inputs is generous; bail
 * out beyond it rather than grow the probe.  The probe set is one all-zero
 * vertex for the constant term, four per input for that input's columns, and
 * then TWO sets of pseudo-random vertices that verify the recovered map.
 *
 * Two sets, because the shader runner clamps COLOR and BCOLOR outputs to [0,1]
 * when pipe_rasterizer_state::clamp_vertex_color is set -- which it is for a
 * compatibility context, GL_CLAMP_VERTEX_COLOR defaulting to GL_TRUE.  A check
 * vertex outside [0,1] would then be compared against a saturated result and
 * every colour would look non-affine.  So colour is verified with inputs inside
 * [0,1], where the clamp cannot fire for a passthrough or a constant, and
 * position and texture coordinates keep the wider, stricter set.
 */
#define WC_HWTL_MAX_IN		8u
#define WC_HWTL_MAX_OUT		16u
#define WC_HWTL_CHECKS		3u
#define WC_HWTL_CHECK_SETS	2u
#define WC_HWTL_NPROBE		(1u + 4u * WC_HWTL_MAX_IN + \
				 WC_HWTL_CHECK_SETS * WC_HWTL_CHECKS)

/*
 * Memoised probe result.
 *
 * The recovered maps depend on exactly two things: the bound vertex shader and
 * the constant buffer it reads.  Nothing else -- not the vertex elements (the
 * maps are from shader INPUTS), not the viewport (folded in afterwards), not
 * the cull state.  So hashing the constant buffer and comparing the shader
 * pointer is a complete key, and an in-place rewrite of the constants is caught
 * because the hash is recomputed from the live bytes every draw.
 *
 * Worth doing: the ioquake3 profile with hardware T&L showed the TGSI
 * interpreter still at ~12% of the frame, entirely from probing 19 vertices per
 * draw at 136 draws per frame.  Consecutive draws in a view share a matrix, so
 * most of those probes are recomputing an answer we already had.
 */
/* One vertex-shader output, as a function of the vertex-shader inputs. */
struct wc_hwtl_slot {
   bool present;
   bool linear;		/* false: constant, and only `bias` matters */
   /*
    * A texture coordinate may be affine in TWO inputs: fixed-function texgen
    * on S and T takes them from the position while R and Q still come from
    * the texcoord attribute (glwctexgen -- object- and eye-linear
    * generation fell back on exactly this).  `two`/`src2` name the second
    * input; its matrix lives beside the slot (wc_hwtl_cache.tex_a2, the
    * draw's tex_a2[]) so that this struct, which every cache hit copies four
    * times, does not grow -- these two bytes are its padding.  Position and
    * colour never use it.
    */
   bool two;
   uint8_t src2;
   unsigned src;	/* input slot, when linear */
   float a[4][4];	/* out[i] = sum_j a[i][j] * in[src][j] + bias[i] */
   float bias[4];
};

/*
 * WAYS, and why TWO and not eight.
 *
 * The note above measured the interpreter at ~12% of an ioquake3 frame; the
 * profile (`q3profile.sh cg`) confirms it -- the cluster
 * fetch_src_file_channel + fetch_source + get_index_registers + store_dest +
 * exec_instruction + wc_hwtl_extract is 11.7% with one texture unit and **17.0%
 * with two**, still the largest driver cost after the pack loop.
 *
 * The two-unit half of that was ALTERNATION, not capacity.  Quake III mixes
 * single-texture draws (HUD, sky) with two-unit ones, `tex_unit` is part of the
 * key, and with one entry consecutive draws evicted each other: 72516 probes a
 * run at a 55% hit rate with multitexture on, against 49219 at 75% with it off --
 * a WORSE hit rate on FEWER draws.
 *
 * Two ways hold both configurations.  EIGHT measured SLOWER on the single-unit
 * path -- 29.5 fps against 30.0 over three runs each -- even though it probed 11%
 * less, because the memoised maps are ~400 bytes per way and the pack loop streams
 * about a megabyte through the caches every frame: spreading the payload over 3.3
 * KB turned a copy that was always hot into one that is usually cold.  The
 * capacity that helps is the smallest that stops the alternation.
 */
#define WC_HWTL_CACHE_WAYS 2u

/*
 * THE KEY IS ITS OWN STRUCT, and that is not cosmetic.
 *
 * A draw builds a key with `= {0}` before the lookup.  While the maps were part
 * of the same struct that zeroed ~1.6 KB on EVERY draw -- about 250 KB a frame at
 * ioquake3's draw rate -- and it cost 0.5 fps, more than the extra ways saved.
 * Keeping the key small keeps that initialisation to a few dozen bytes and keeps
 * the scan's working set to one or two cache lines.
 */
struct wc_hwtl_key {
   bool valid;
   const void *vs;
   /*
    * The shader's token pointer and its shape, alongside its address.
    *
    * The address alone is the identity only while the shader lives.  With one
    * entry a freed-and-recycled draw_vertex_shader could false-hit for a single
    * draw; with eight ways a stale key can sit there much longer, and the
    * constant-buffer pointer is Quake III's persistent one, so it does not
    * discriminate.  Two more compares -- the tokens the shader was built from and
    * its input/output/instruction counts -- mean a recycled address has to match
    * a different shader's token allocation AND its shape to be believed.  It is a
    * narrowing, not a proof: there is no refcount to take on a
    * draw_vertex_shader, unlike the texture cache which pins its resource.
    */
   const void *vs_tokens;
   unsigned vs_shape;
   const void *cptr;
   unsigned csize;
   uint32_t chash;
   bool clamp;
   unsigned tex_unit;
};

struct wc_hwtl_cache {
   struct wc_hwtl_key key;
   unsigned nin;
   int pos_slot, col_slot, tex_slot[2];
   /* The recovered maps live in the entry, so one way is self-contained. */
   struct wc_hwtl_slot pos, col, tex[2];
   /* The second input's matrix of a two-input texcoord (tex[i].two). */
   float tex_a2[2][4][4];
   /*
    * ABI 1.50: the texgen decision, verified against the interpreter on this
    * entry's constant buffer (the key hashes it, so a hit serves the same
    * matrices).  `texgen_codes` zero = the probe ran and texgen was not
    * taken (unrecognized, refused, or the verify disagreed).
    */
   uint32_t texgen_codes;
   float texgen_it[9];		/* row-major inverse-transpose, rescale folded */
   float texgen_mv[16];		/* stream order, wc3c_emit_transform's */
   float texgen_cur[4];		/* the current-texcoord constant */
};

/*
 * One vertex program the token recogniser has been checked against.
 *
 * The recogniser (wc_hwtl_recognise) reads the transform out of the constant
 * buffer instead of interpreting the shader, which is the whole point -- but a
 * map that is never checked is a guess with extra steps.  The interpreter runs
 * ONCE for a program, the two answers are compared, and only then is the
 * recogniser trusted for it.  A disagreement poisons the program instead: the
 * interpreter keeps serving it, exactly as before.
 *
 * Keyed the same way the cache key identifies a shader -- the token allocation
 * plus its shape -- with the same caveat: there is no refcount to take on a
 * draw_vertex_shader, so a freed-and-recycled token allocation of the same
 * shape would be treated as already checked.  What that costs is one skipped
 * cross-check on a program the recogniser has itself verified token by token,
 * which is the standing the fragment-program recognisers already have.
 *
 * Per context, not global: the table is mutable state on a hot-ish path and
 * wildcat_vbuf_render is the natural owner, so no two threads share it.
 */
#define WC_HWTL_CHECKED_MAX 8u

/*
 * What a recogniser read out of a program's tokens, kept once the program
 * is trusted so a later cache miss rebuilds its maps from the CURRENT
 * constants without parsing the tokens again.  The tokens are the key, so
 * the shape cannot have changed; everything that depends on the draw (the
 * constant values, which texcoord outputs it needs) is re-checked by
 * wc_hwtl_prog_rebuild.
 */
struct wc_hwtl_skel {
   bool valid;
   bool lit;
   int8_t mvp_out, fog_out;
   uint8_t mvp_in;
   uint16_t mvp_base, mv_base;	/* unlit: the chains' constant bases */
   uint32_t computed;		/* lit: outputs written by anything but a copy */
   int8_t copy_in[WC_HWTL_MAX_OUT];
};

struct wc_hwtl_checked {
   const void *tokens;
   unsigned shape;
   bool trusted;	/* false: checked and DISAGREED -- never read it again */
   struct wc_hwtl_skel skel;
};

enum wildcat_tex_mode {
   WILDCAT_TEX_MODE_RGBA,
   WILDCAT_TEX_MODE_BITMAP_MASK,
};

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
   uint32_t address[6];
   /*
    * The mip chain, when this entry has one.  `levels` counts levels from the
    * view's first_level, which is this entry's level 0; 1 means no chain.  Only
    * the addresses are stored: a mipmapped entry is required to be unpadded
    * (see wildcat_vbuf_mip_levels), so level i's extents are exactly
    * wildcat_mip_extent(width, i) and do not need remembering.
    */
   uint32_t level_address[WC3C_TEX_MAX_LEVELS];
   unsigned levels;
   uint32_t target;		/* WC3C_TEX_TARGET_* sampler target */
   uint32_t map_count;
   uint32_t width, height, depth; /* padded POT allocation extents */
   unsigned view_target;
   unsigned view_format;
   unsigned first_level, last_level;
   unsigned first_layer, last_layer;
   unsigned swizzle[4];
   unsigned mirror_axes;
   enum wildcat_tex_mode mode;
   /* ABI 1.92: the DRM_WILDCAT_TEX_FORMAT_* every map and level of this entry
    * is stored in (wildcat_vbuf_texel_format); RGBA8 when it is 0. */
   uint32_t format;
   /*
    * The shared object this entry was filled FROM, when it was filled by the
    * engine out of another process's render target, else 0.
    *
    * Such an entry cannot be identified by its pipe_resource, because a
    * compositor makes a NEW one every frame: it imports the client's dma-buf
    * as a fresh EGLImage per commit, so `res` is a different pointer each time
    * even though the memory behind it is the same buffer the client keeps
    * recycling.  Keyed on the pointer, every frame missed, allocated another
    * padded image -- 4 MB for a 1024x768 client -- and the LRU threw the
    * GAME's textures out to make room.  Measured: 96 732 evictions in one
    * timedemo, 74.8 uploads per frame, 83% of the client's wall clock in the
    * texture path, 2.7 fps.
    *
    * The GEM handle is stable across re-imports of the same dma-buf, because
    * drmPrimeFDToHandle returns the same handle for the same object in the
    * same file, so it is the identity this entry actually has.
    */
   uint32_t src_gem;
   /*
    * The render's frame_serial when this entry was last filled from a shared
    * buffer -- by the engine copy or by the fallback that maps the committed
    * buffer -- else 0.  A compositor splits one window into a draw per damage
    * scissor, and every one of them used to re-copy it: a TEXCOPY that
    * returned EBUSY, then a map, a full convert and a TEX_UPLOAD, several times
    * per composed frame.  Within the frame, the same `res` gives the same
    * pixels, so the fill is reused; the next frame fills again, because a
    * compositor that keeps one EGLImage per wl_buffer sees new pixels behind
    * the same resource when the client commits it again.
    */
   uint64_t shared_frame;
   /* Texcoord scale onto the padded image, recovered on a hit so the scale
    * follows the texture rather than the last upload. */
   float s_scale, t_scale, r_scale;
   float s_bias, t_bias, r_bias;
   uint64_t last_use;		/* LRU clock stamp */
   /*
    * ABI 1.67: rows [dirty_y0, dirty_y1) of level 0 were written by maps since
    * this entry was uploaded, and `dirty_generation` is the timestamp the
    * resource has once all of them are unmapped.  See
    * wildcat_vbuf_tex_note_write().
    */
   unsigned dirty_generation;
   unsigned dirty_y0, dirty_y1;
   /* ABI 1.70: and columns [dirty_x0, dirty_x1) of those rows. */
   unsigned dirty_x0, dirty_x1;
   /*
    * ABI 1.97: the engine copied the framebuffer into [ew_x0, ew_x1) x
    * [ew_y0, ew_y1) of level 0, so softpipe's copy of those texels is stale
    * until wildcat_vbuf_tex_settle reads them back.
    */
   bool engine_written;
   unsigned ew_x0, ew_y0, ew_x1, ew_y1;
};

/* ABI 1.31 fog: defined with its recognizer, below. */
struct wildcat_fog_program {
   /* WC3C_FOG_LINEAR, _EXP or _EXP2: which tail the factor is (wc_fog_tail). */
   unsigned mode;
   int params_slot;
   int fog_color_slot;
   /* Constant primary colour, or -1 when the program reads COLOR[0]. */
   int frag_color_slot;
   /* ABI 1.53: the two-unit MODULATE prefix (wildcat_vbuf_two_unit_fog_program). */
   bool two_unit;
   unsigned coord_input[2];
   bool base_rgb;
};

/*
 * ABI 1.35.  A recognized single-sampler fixed-function texture environment.
 *
 * `env_mode` and `base_format` are the hardware pair the emitter's vendor
 * matrix is indexed by.  `env_color_slot` names the FS constant holding
 * GL_TEXTURE_ENV_COLOR (GL_BLEND only, -1 otherwise) and `primary_color_slot`
 * the one holding the primary colour when st/mesa folded glColor into a
 * constant instead of a COLOR varying -- -1 when the colour really is a
 * varying, which is the ordinary case.
 */
struct wildcat_texenv_program {
   uint32_t env_mode;
   uint32_t base_format;
   int env_color_slot;
   int primary_color_slot;
   /* ABI 1.52: GL_MODULATE with GL_SEPARATE_SPECULAR_COLOR -- st adds the
    * COLOR[1] varying after the environment (wildcat_vbuf_texenv_sepspec). */
   bool separate_specular;
   /* ABI 1.71: GL_DECAL's interpolating program does not say which base
    * format it was compiled for, so the sampler view has to; see
    * wildcat_vbuf_decal_view_ok. */
   bool base_format_from_view;
   /* ABI 1.93: env_mode WC3C_TEXENV_COMBINE's combiner state
    * (wildcat_vbuf_texenv_combine_program). */
   struct wc3c_tex_combine combine;
   /* The constant st/mesa folded a glTexCoord set outside glBegin into, else
    * -1; see wildcat_vbuf_texenv_coord_ok. */
   int coord_const_slot;
};

/* What the two-unit readers hand the sync beyond the two modes: each unit's
 * base format and GL_TEXTURE_ENV_COLOR slot, and unit 1's combiner when it
 * is WC3C_TEXENV_COMBINE (wildcat_vbuf_two_unit_env_program). */
struct wildcat_two_unit_env {
   uint32_t base_format[2];
   int env_color_slot[2];
   /* A fixed glTexCoord folded into an FS constant for either sampler. */
   int coord_const_slot[2];
   /* The constant st/mesa folded a constant glColor into, else -1. */
   int primary_color_slot;
   struct wc3c_tex_combine combine1;
};

/*
 * One memoised fragment-recognizer verdict; see the fs_memo field below.
 * `kind` says which recognizer (and which unit/arity variant of it) the
 * verdict belongs to, `ok` is its boolean answer, and the union carries the
 * recognizer's outputs when ok.
 */
enum wc_fs_memo_kind {
   WC_FS_MEMO_TEXENV0,		/* texenv_program, logical sampler 0 */
   WC_FS_MEMO_TEXENV1,		/* texenv_program, logical sampler 1 */
   WC_FS_MEMO_TWO_UNIT,		/* two_unit_modulate_shader */
   WC_FS_MEMO_BITMAP0,		/* bitmap_mask_shader, logical sampler 0 */
   WC_FS_MEMO_BITMAP1,		/* bitmap_mask_shader, logical sampler 1 */
   WC_FS_MEMO_FOG,		/* fog_program */
   WC_FS_MEMO_UNTEXTURED,	/* untextured_passthrough */
};
#define WC_FS_MEMO_MAX 24u
struct wc_fs_memo {
   const struct sp_fragment_shader_variant *variant;	/* key only, never deref */
   enum wc_fs_memo_kind kind;
   bool ok;
   union {
      struct wildcat_texenv_program texenv;
      struct {
         unsigned coord_input[2];
         bool base_rgb[2];
         uint32_t env_mode[2];	/* WC3C_TEXENV_* per hardware unit */
         int rgb_slot;	/* >= 0: the REPLACE form's folded rgb */
         int alpha_slot;	/* >= 0: the REPLACE form's folded alpha */
         /* ABI 1.93: both units' base formats, environment colour slots
          * and unit 1's combiner (wildcat_vbuf_two_unit_env_program). */
         struct wildcat_two_unit_env env;
      } two_unit;
      struct wildcat_fog_program fog;
   } u;
};

/*
 * ABI 1.44: what a fixed-function vertex program's uniforms and inputs MEAN.
 *
 * Mesa builds its lit vertex programs with state-tagged uniforms
 * (nir_variable::state_slots: STATE_LIGHT i STATE_DIFFUSE, STATE_LIGHTPROD,
 * STATE_MATERIAL k, STATE_LIGHT_POSITION_NORMALIZED i, ...) and inputs named
 * by VERT_ATTRIB.  That NIR reaches this driver through
 * pipe_context::create_vs_state, where softpipe turns it into the TGSI the
 * draw module runs -- and drops the names.  So the wrapper below reads the
 * tags first and keeps them, keyed on the TGSI tokens the draw module will
 * hand back, and the lit draw path reads the light vectors and colours out
 * of the constant buffer by slot instead of recognising instructions.
 * Slots are vec4 indices (driver_location); -1 = the program has no such
 * uniform.
 */
#define WC_VS_SEM_MAX	32u
/* Every light the GL core can enable: Mesa's MAX_LIGHTS, 8 in the tree and
 * 32 in the packaged build (packages/debian/README.md).  The engine takes 32
 * since ABI 1.76; an older kernel 8, which the draw checks. */
#define WC_VS_SEM_LIGHTS ((unsigned)MAX_LIGHTS)
static_assert(MAX_LIGHTS <= WC3C_MAX_LIGHTS,
              "more GL lights than the engine's light table holds");

/*
 * What the packer must do to the vertex normal before the engine dots
 * it with the light table.  RAW is every form shipped before this: GL's
 * normal is already the one the engine wants.  The others compute the
 * shader's OWN normal on the CPU -- exactly, in float -- which is what lets
 * GL_NORMALIZE and anisotropic modelviews run native at all.
 */
enum wc_lit_normal_mode {
   WC_LIT_N_RAW = 0,
   WC_LIT_N_UNIT,		/* normalize the object normal (GL_NORMALIZE) */
   WC_LIT_N_XFORM,		/* inverse-transpose into eye space */
   WC_LIT_N_XFORM_UNIT,		/* ... and normalize (GL_NORMALIZE there) */
};

struct wc_vs_semantics {
   const void *tokens;
   bool valid;
   bool lit;			/* any lighting state uniform */
   bool unsupported;		/* a lighting form this ABI does not take */
   bool positional;		/* STATE_LIGHT_POSITION: a positional light */
   bool attenuated;		/* STATE_LIGHT ATTENUATION: live attenuation */
   bool spot;			/* STATE_LIGHT_SPOT_DIR_NORMALIZED: a spot */
   bool two_sided;		/* back products / back material present */
   int scenecolor_b;
   bool eye_space;		/* STATE_MODELVIEW_MATRIX_INVTRANS: lit in eye space */
   bool normalize;		/* a frsq: GL_NORMALIZE's normalize of the normal */
   int in_normal, in_color;	/* vertex input index, -1 = absent */
   int cur_normal, cur_color;	/* STATE_CURRENT_ATTRIB slots */
   int normal_scale;
   int model_ambient, scenecolor;
   int light_pos[WC_VS_SEM_LIGHTS], light_half[WC_VS_SEM_LIGHTS];
   int light_amb[WC_VS_SEM_LIGHTS], light_dif[WC_VS_SEM_LIGHTS];
   int light_spec[WC_VS_SEM_LIGHTS];
   int prod_amb[WC_VS_SEM_LIGHTS], prod_dif[WC_VS_SEM_LIGHTS];
   int prod_spec[WC_VS_SEM_LIGHTS];
   /* the BACK-face products (STATE_LIGHTPROD, MAT_ATTRIB_BACK_*) */
   int prod_amb_b[WC_VS_SEM_LIGHTS], prod_dif_b[WC_VS_SEM_LIGHTS];
   int prod_spec_b[WC_VS_SEM_LIGHTS];
   int mat[10];			/* STATE_MATERIAL k, Mesa's front/back interleave */
   /*
    * The CPU fixed-function T&L executor's extras (wc_ffl): the slots the
    * forms the ENGINE refuses still need -- positional/attenuated/spot
    * lights and the matrix rows.  Recording them does not change any
    * refusal: `unsupported` keeps the hardware reader's meaning, and the
    * executor applies its own supported-shape test.
    */
   int in_pos;			/* vertex input index of POSITION */
   int in_tex[8];		/* vertex input index of TEX0..TEX7 */
   int cur_tex[8];		/* STATE_CURRENT_ATTRIB slots of TEX0..7 */
   /*
    * ABI 1.50: sphere/normal/reflection texgen, read from the NIR shape by
    * wc_vs_texgen_capture.  `texgen_out` is the GL texcoord index whose
    * TEXi output the shape generates (-1: none recognized); `texgen_codes`
    * is the packed register-110..113 word (WC3C_TEXGEN_* per coordinate,
    * S lowest byte), zero when nothing was recognized.  Pass-through
    * components (0xa8) are sourced from the current-texcoord constant
    * cur_tex[texgen_out] -- shapes with a texcoord ARRAY input beside
    * generation are not recognized.  `texgen_normalize` marks the
    * GL_NORMALIZE wrap of the transformed normal (refused: the engine's
    * table rsqrt is the lighting campaign's closed negative), and
    * `texgen_rescale` the STATE_NORMAL_SCALE multiply (folded into the
    * normal matrix instead).
    */
   int texgen_out;
   uint32_t texgen_codes;
   bool texgen_normalize;
   bool texgen_rescale;
   /*
    * Whether the LIGHTING normal is wrapped in normalize, read exactly
    * from the frsq instructions instead of inferred from "an frsq exists"
    * -- a positional-light program normalizes its light vector too, so the
    * marker alone cannot tell GL_NORMALIZE there.  `known` is true only when
    * EVERY frsq in the program was classified (a normal wrap, or a light
    * vector's); an unclassified one leaves the old marker in charge.
    */
   bool lit_normal_wrap_known;
   bool lit_normal_normalized;
   /* Each matrix ROW is its own uniform (ffvertex load_state_mat4 registers
    * row i with firstrow == lastrow == i), so four slots per matrix. */
   int mvp_t[4], mv_t[4], mvinv[4];
   int light_position[WC_VS_SEM_LIGHTS];	/* raw STATE_LIGHT_POSITION */
   int light_atten[WC_VS_SEM_LIGHTS];	/* STATE_LIGHT ATTENUATION */
   int light_spot[WC_VS_SEM_LIGHTS];	/* STATE_LIGHT_SPOT_DIR_NORMALIZED */
   /* ffvertex's build_atten_pointsize: (a, b, c) and (size, min, max). */
   int point_att, point_size;
};

/* The fast packer's per-draw state (wc_pack_fast_triangles); lives in the
 * renderer, not on wildcat_hwtl_draw's stack (hwtl-draw-locals-not-free). */
struct wc_pack_fast {
   const uint8_t *tex_base;	/* NULL: untextured (no texcoord words) */
   const uint8_t *tex2_base;	/* unit 1's pair, or NULL (then 2 words) */
   const uint8_t *col_base;	/* NULL: constant colour (flat[]) */
   const uint8_t *pos_base;
   const void *idx;
   unsigned tex_stride, tex2_stride, col_stride, pos_stride;
   unsigned index_size;		/* 0, 1, 2 or 4 */
   unsigned start, max_index, stride;
   int bias;
   /* 0 flat, 1 RGBA8, 2 BGRA8, 3 float4, 4 float4 clamped, 5 float3,
    * 6 float3 clamped (alpha 1). */
   unsigned col_mode;
   bool rgba;
   bool pos_2d;			/* R32G32_FLOAT position: z packs as 0 */
   bool flat_shade;		/* GL_FLAT: the provoking vertex's colour */
   bool flat_first;		/* ...under the first-vertex convention */
   float flat[4];
};

struct wildcat_vbuf_render {
   struct vbuf_render base;

   struct softpipe_context *softpipe;
   /* ABI 1.44: the recorded vertex-program semantics; see wc_vs_semantics. */
   struct wc_vs_semantics vs_sem[WC_VS_SEM_MAX];
   unsigned vs_sem_next;
   /*
    * Texture units, indexed by HARDWARE unit -- which is also the Cougar index
    * (C3TexSetMasks' allocMask = 1 << unit).  `texture_units` is how many are
    * live, 0, 1 or 2, and `texture_unit[i]` is the LOGICAL fragment sampler
    * lowered onto hardware unit i.  A lone sampler 1 still lands on hardware
    * unit 0, which is what keeps a one-unit draw on the proven single-unit
    * stream whichever logical unit the state tracker named.
    */
   unsigned texture_units;
   unsigned texture_unit[2];
   /*
    * Fragment-recognizer memo, per VARIANT (not per draw).  Every fragment
    * recognizer -- texenv, two-unit modulate, bitmap mask, fog -- is a pure
    * function of the variant's immutable tokens, yet each used to re-parse
    * per DRAW: Quake III paid ~2.3% of its cycles parsing the same three
    * programs 155 times a frame (perf: tgsi_parse_token 1.05% +
    * next_token 0.76% + the recognizers).  This supersedes the C5 one-shot
    * gate memo, which only folded the two parses of a single draw into one.
    *
    * Safety: softpipe frees variants ONLY in delete_fs_state
    * (sp_state_shader.c walks the shader's whole variant list there), which
    * wildcat_delete_fs_state hooks to flush this cache -- so a freed
    * variant's recycled address can never false-hit.  The cached verdicts
    * are never dereferenced through the variant pointer; it is a key only.
    */
   struct wc_fs_memo fs_memo[WC_FS_MEMO_MAX];
   unsigned fs_memo_next;
   /*
    * Freshen override: while wildcat_vbuf_freshen_resource maps THIS
    * resource, the readback plan fills it from the glass even though it is
    * not the bound colour buffer -- that is the whole point of a sibling
    * freshen (checkpoint-on-switch, the swap-time present copy).  Scoped
    * strictly to the freshen call; an ordinary READ of an unbound buffer
    * still takes the shadow, which is what keeps front and back distinct.
    */
   struct pipe_resource *freshen_target;
   /*
    * The windowed display attachments flushed since the last flush, most
    * recent first.  At swap the dri frontend flushes every attachment and
    * the BACK -- the presented one -- LAST, before the end-of-frame flush;
    * wildcat_flush(END_OF_FRAME) then copies the presented attachment's
    * shadow into the other one, which is what the post-swap front
    * logically contains.  Glass fills belong to native_color ONLY: at swap
    * time the pipe framebuffer can still point at a buffer that merely was
    * bound (state is lazy), so no bound-vs-holder test can decide a
    * sibling's source -- swapbuffers-behavior's green checkpoint was
    * overwritten with the red glass by exactly such a test.  Weak
    * pointers, recorded and consumed inside one GL call.
    */
   struct pipe_resource *disp_flushed[2];	/* REFERENCED registry */
   struct pipe_resource *disp_last;		/* weak: last flushed */
   /*
    * Semantic INDEX of the varying carrying each hardware unit's coordinate.
    * For one unit it is the logical sampler, the assumption the driver has
    * always made; for two it is read off the recognized program's inputs, so a
    * state tracker that paired them differently would be caught rather than
    * silently sampled with the wrong coordinate.  The semantic NAME is not
    * stored: the lookups try TEXCOORD then GENERIC, which is what the
    * recognizer accepted.
    */
   unsigned coord_index[2];
   bool have_texcoord[2];
   /*
    * Where each unit's coordinate lands in the DRAW MODULE's vertex, in floats.
    * Recorded while the layout is built rather than computed from the unit
    * index: a unit whose varying is absent emits no attribute at all, so unit
    * 1's coordinate is not at a fixed offset -- it moves forward when unit 0 has
    * none.  (The historical single-unit constant 8 was position + colour.)
    */
   unsigned coord_offset[2];
   bool warned_unsupported_tex;
   bool warned_readback;
   bool warned_depth_readback;
   /* Texcoord scale onto the uploaded power-of-two image, per hardware unit;
    * 1.0 when the texture is already POT and normalized. */
   float tex_s_scale[2];
   float tex_t_scale[2];
   float tex_r_scale[2];
   float tex_s_bias[2];
   float tex_t_bias[2];
   float tex_r_bias[2];
   /* The exact st/mesa glBitmap shader is represented as white RGB plus a
    * binary alpha mask.  Fragment state consumes this flag to discard the
    * clear mask pixels while MODULATE preserves the saved raster colour. */
   bool bitmap_mask;
   /* An RGB-only target does not store alpha, so alpha can carry bitmap
    * coverage even when the saved raster colour has alpha zero. */
   bool bitmap_alpha_carrier;
   struct wc_pack_fast pack_fast_state;
   /* softpipe dirty bits held back while draws go native; see
    * wildcat_sp_update_derived_native. */
   unsigned sp_dirty_deferred;
   /* The resident set.  See struct wildcat_tex_entry. */
   struct wildcat_tex_entry tex_cache[WILDCAT_TEX_CACHE_SLOTS];
   uint64_t tex_clock;
   struct wildcat_screen *screen;
   struct wildcat_cs cs;

   /*
    * The one colour resource whose pixels currently live in the hardware
    * target.  Binding an FBO does not make it hardware-owned: TexImage data
    * remains authoritative until a successful native clear or draw modifies
    * that resource.  Holding a reference also prevents pointer reuse from
    * turning an unrelated later resource into a false ownership match.
    */
   struct pipe_resource *native_color;

   /* A true softpipe draw can make the backing store newer than the physical
    * target.  Keep that ownership explicit so later draws stay in softpipe
    * until a successful native clear re-establishes hardware ownership. */
   struct pipe_resource *software_color;

   /*
    * A frame has just ended and no framebuffer has been bound since.
    *
    * The next window-system colour buffer bound in that state is a back buffer
    * the window system has just recycled, and EGL_SWAP_BEHAVIOR defaults to
    * EGL_BUFFER_DESTROYED -- its previous pixels are undefined by the
    * specification, so nothing has to be loaded into the hardware target
    * before drawing into it.  See the adoption site in
    * wildcat_set_framebuffer_state().
    */
   bool frame_boundary;

   /*
    * Counts this context's end-of-frame flushes, starting at 1.  A texture
    * filled from another process's buffer is valid for the rest of the frame
    * it was filled in (wildcat_tex_entry::shared_frame), and no longer: a
    * compositor does not dispatch a client's next commit while it is drawing
    * a frame, so the buffer it sampled cannot change until that frame is
    * swapped.
    */
   uint64_t frame_serial;
   uint64_t x11_policy_frame;
   bool x11_policy_valid;

   /*
    * The canonical-ARGB rows a colour readback returns, kept between reads.  A
    * render-node window stages its whole target every frame, and a fresh
    * 1.2 MB malloc for a 640x480 window is an mmap/munmap pair with first-touch
    * faults over every page, every frame.
    */
   uint32_t *readback_scratch;
   size_t readback_scratch_texels;

   /* The hardware accumulation half mirrors Mesa's signed-16 software shadow
    * only while every successful operation has reached both copies. */
   bool accum_hw_valid;

   /* Depth ownership mirrors color ownership.  Hardware depth has a separate
    * allocation from the softpipe resource, so every consumer must know which
    * copy contains the newest samples.  These two pointers describe DEPTH
    * only; stencil has its own authority below.  A packed Gallium resource may
    * legitimately have hardware-owned stencil beside software-owned depth. */
   struct pipe_resource *native_depth;
   struct pipe_resource *software_depth;
   /*
    * STENCIL OWNERSHIP IS SEPARATE FROM DEPTH, and getting that wrong cost 14
    * piglit tests (ABI 1.34, caught before shipping).
    *
    * The two live in one Gallium resource and one pair of hardware allocations,
    * so it is tempting to track them together -- but they are written by
    * different operations.  `depthstencil-default_fb-*` does a NATIVE depth
    * clear and then does all its stencil work in software: depth is legitimately
    * hardware-owned while stencil is legitimately software-owned, at the same
    * instant, for the same resource.  Reading the hardware stencil planes back
    * on the strength of DEPTH ownership overwrote correct software stencil with
    * planes nothing had ever written.
    *
    * So this is set only by an operation that actually put stencil on the
    * hardware -- a native stencil clear, or a native draw whose stencil
    * operations write -- and dropped only when software writes the stencil
    * plane (or an untyped packed-ZS write might have done so).
    * wildcat_depth_readback_fill() reads the stencil half only while it holds.
    */
   struct pipe_resource *native_stencil;

   /* A native depth clear may deliberately skip the expensive softpipe fill.
    * Preserve its value so the first software draw can materialize the shadow
    * before reading or writing the packed depth/stencil resource. */
   bool shadow_depth_clear_pending;
   double shadow_depth_clear_value;
   /*
    * The same deferral for COLOUR.  softpipe_clear() only flags tiles; the
    * cost lands in the next flush, which packs every flagged tile
    * float->UNORM8 through util_format_x8r8g8b8_unorm_pack_rgba_float.
    * Measured at 89% of a clearing frame -- 39.2 ms for one
    * fullscreen glClear at 1024x768, about 20 MPixel/s against the 417
    * MPixel/s the hardware CLEAR does.  See
    * docs/15-testing-and-instruments.md section 15.11.
    */
   /*
    * ONE ENTRY PER RESOURCE, not one per context.  A deferred clear belongs to
    * the resource that was bound when it was deferred, and a double-buffered
    * GLX client alternates between two of them: the winsys exchanges the
    * resources on every SwapBuffers, so a single slot is overwritten by the
    * next frame's clear and the previous buffer's clear is lost.  That is
    * exactly what `gl-1.0-swapbuffers-behavior` and `gl-1.0-front-invalidate-
    * back` caught -- both clear one buffer, swap, and read the other.
    *
    * Four slots cover a double- or triple-buffered chain plus an FBO with room
    * to spare, so in practice an entry is refreshed by the next clear of the
    * same resource and never evicted.  A game therefore still pays nothing:
    * nothing ever reads its colour shadow, so nothing ever materialises one.
    */
   struct wildcat_shadow_clear {
      struct pipe_resource *res;	/* referenced while pending */
      union pipe_color_union value;
      uint32_t mask;
   } shadow_color[WILDCAT_SHADOW_CLEAR_SLOTS];

   /*
    * ABI 1.66, compositor side: what BIND said about an imported buffer's
    * snapshot, good for the rest of the frame it was asked in.  Within a frame
    * the answer cannot change -- the producer only refills a snapshot after
    * this file releases the buffer -- and a compositor samples one buffer once
    * per damage rectangle, so asking the kernel each time would be one ioctl
    * per draw.  A refusal is remembered too.
    */
   struct wildcat_snapshot_seen {
      uint64_t frame;
      uint32_t gem_handle;
      bool ok;
      uint32_t address, width, height;
   } snapshot_seen[4];
   unsigned snapshot_seen_next;

   /* softpipe's own rasterize stage, kept alive for off-screen blits and any
    * future per-draw fallback. */
   struct draw_stage *fallback_stage;
   struct draw_stage *native_stage;

   /* True when the last emitted draw flipped y; the readback has to undo
    * exactly what the draw did. */
   bool last_flip_y;

   /* pipe->blit and per-draw conformance fallbacks may use the draw module to
    * render into software resources.  Those draws must stay on softpipe: the
    * native backend only has the live scanout as a physical destination. */
   bool software_render;
   /*
    * wildcat_hwtl_draw_multi hands a range the engine declined back to
    * wildcat_draw_vbo; this skips the engine attempt there, which would only
    * decline the same range again.
    */
   bool hwtl_skip;
   /*
    * The divert's bounds pre-pass (wildcat_vbuf_draw_bounds): while set, the
    * vbuf render only accumulates window-space positions and emits nothing.
    */
   bool bounds_only;
   bool bounds_hit;
   float bounds_min[2], bounds_max[2];

   /*
    * True while softpipe is installing its tile caches from inside
    * set_framebuffer_state.  sp_tile_cache_set_surface() maps EVERY bound
    * surface PIPE_MAP_READ_WRITE | PIPE_MAP_UNSYNCHRONIZED and holds the
    * mapping for the lifetime of the binding (sp_tile_cache.c:202, reached from
    * sp_state_surface.c:63 and :73).  That mapping is softpipe's own
    * bookkeeping, not a write by the client, so it must not transfer resource
    * ownership to software -- doing so diverted every depth-testing draw in
    * ioquake3 to the CPU and cost 19.1 -> 0.1 fps.
    */
   bool binding_framebuffer;

   /*
    * A fullscreen drawable can be resized before X commits its CRTC mode.
    * Recheck once before rendering and once after its first window-system
    * flush; ordinary rebinds of the same display drawable leave these clear.
    * See docs/12-buffers-and-presentation.md section 12.2.4.
    */
   unsigned scanout_fb_width;
   unsigned scanout_fb_height;
   bool scanout_recheck_before_render;
   bool scanout_transition_pending;

   void *(*fallback_texture_map)(struct pipe_context *pipe,
                                 struct pipe_resource *resource,
                                 unsigned level, unsigned usage,
                                 const struct pipe_box *box,
                                 struct pipe_transfer **out_transfer);
   void (*fallback_flush_resource)(struct pipe_context *pipe,
                                   struct pipe_resource *resource);
   void (*fallback_blit)(struct pipe_context *pipe,
                         const struct pipe_blit_info *info);
   void (*fallback_flush)(struct pipe_context *pipe,
                          struct pipe_fence_handle **fence, unsigned flags);
   void (*fallback_clear)(struct pipe_context *pipe, unsigned buffers,
                          uint32_t color_clear_mask,
                          uint8_t stencil_clear_mask,
                          const struct pipe_scissor_state *scissor_state,
                          const union pipe_color_union *color, double depth,
                          unsigned stencil);
   void (*fallback_draw_vbo)(struct pipe_context *pipe,
                             const struct pipe_draw_info *info,
                             unsigned drawid_offset,
                             const struct pipe_draw_indirect_info *indirect,
                             const struct pipe_draw_start_count_bias *draws,
                             unsigned num_draws);
   void (*fallback_set_framebuffer_state)(struct pipe_context *pipe,
                                          const struct pipe_framebuffer_state *fb);
   void (*fallback_set_polygon_stipple)(struct pipe_context *pipe,
                                        const struct pipe_poly_stipple *stipple);
   void (*fallback_set_sample_coverage)(struct pipe_context *pipe,
                                        bool enabled, float value,
                                        bool invert);
   bool sample_coverage_enabled;
   bool sample_coverage_invert;
   float sample_coverage_value;

   /*
    * ABI 1.33: the live polygon stipple, in Gallium's own form -- 32 rows with
    * bit 31 the leftmost pixel and row 0 the TOP row of the window, which is
    * what st_update_polygon_stipple hands the driver after inverting GL's
    * bottom-origin pattern.
    *
    * `poly_stipple_hw` says the draw module's own pstipple stage has been
    * gated out of the pipeline (draw_enable_poly_stipple) because the hardware
    * carries the pattern instead.  Leaving that stage in would lower the
    * fragment shader to a texture sample, which this driver's recogniser
    * rejects, so the draw would divert for `texture-program` and nothing would
    * be gained.  The gate is put back around every software divert, because
    * softpipe has no other source for the pattern.
    */
   uint32_t poly_stipple[32];
   bool poly_stipple_hw;
   /*
    * The Cougar applies GL_POLYGON_OFFSET_FILL per fragment on every native
    * path (the polygon raster mode's offset bit and registers 13/14), so the
    * draw module's offset stage is kept off FILL faces
    * (draw_enable_poly_offset_fill).  With it on, a CPU-T&L draw was offset
    * twice -- the stage moved the vertices' window z by units * 2 LSB and the
    * hardware added units * 1 LSB more: glwcoffset measured 3 LSB per unit and
    * twice the slope term.  Put back around every software divert, because
    * softpipe has no other source of the offset.
    */
   bool poly_offset_hw;

   /*
    * Hardware-T&L probe scratch.  Kept with the context rather than on the
    * stack: it is 14 KB and the probe runs once per draw.  See the HWTL
    * section for the layout of the probe set.
    */
   float hwtl_in[WC_HWTL_NPROBE][WC_HWTL_MAX_IN][4];
   float hwtl_out[WC_HWTL_NPROBE][WC_HWTL_MAX_OUT][4];
   /*
    * ABI 1.50: the recognized-texgen output slot, exempted from the probe's
    * finite check for the CURRENT probe only (-1 otherwise).  The sphere /
    * reflection shapes divide by |eye position|, which is 0 on the all-zero
    * bias-probe vertex, so their tex output is NaN there by construction --
    * that is why those shaders read "cannot be probed" before this ABI.  The
    * position and colour outputs stay checked, and the texgen output is
    * verified numerically on the check vertices instead.
    */
   int hwtl_nan_ok_slot;
   /*
    * The packer's lighting-normal transform.  It lives here, not on
    * wildcat_hwtl_draw's stack: a 128-byte local in that function cost 2-5%
    * of glwcscene through the pack loop's register allocation
    * (docs/09-geometry-engine.md section 9.16), and this is read through the wvr pointer the loop
    * already has.
    */
   float lit_nm[9];
   unsigned lit_normal_mode;
   /* Eye-space positions for position-dependent lighting under the
    * CPU-normal form -- the modelview rows the packer applies, and the
    * inverse the engine's transform is right-multiplied by. */
   float lit_mv[12];
   float lit_mvi[12];
   bool lit_pos_eye;
   /* Each way holds a key and the maps recovered under it; see
    * WC_HWTL_CACHE_WAYS.  `hwtl_victim` is the round-robin replacement index and
    * `hwtl_fill` the entry the probe in flight will fill. */
   struct wc_hwtl_cache hwtl_cache[WC_HWTL_CACHE_WAYS];
   unsigned hwtl_victim;
   struct wc_hwtl_cache *hwtl_fill;
   /* Vertex programs the token recogniser has been cross-checked against the
    * interpreter for; see wc_hwtl_checked_find(). */
   struct wc_hwtl_checked hwtl_checked[WC_HWTL_CHECKED_MAX];
   unsigned hwtl_nchecked;
   /* The MVP columns wc_hwtl_recognise_lit gathers from the recorded row
    * slots, which need not be adjacent in the constant buffer. */
   float hwtl_lit_mvp[16];
   bool warned_hwtl_format;

   struct vertex_info vinfo;
   bool have_color;
   /* The constant colour to use when there is no COLOR varying; see
    * wildcat_vbuf_vertex_info().  White until proven otherwise. */
   float flat_color[4];
   bool warned_flat_color;
   /*
    * ABI 1.31 fog.  `fog_ok` is set per draw by the token recognizer and read
    * by both the divert decision and the fragment-state builder, so the two
    * can never disagree about whether this program's fog is expressible.
    */
   bool fog_ok;
   /* Why fog_ok is false for this fogged draw (wc_fog_reason_note). */
   const char *fog_decline;
   /*
    * ABI 1.32: the modelview the fog gate recovered for this draw, in stream
    * order.  Valid only while fog_ok; armed on the command stream just before
    * the state block so the kernel sees it paired with fog.
    */
   float fog_modelview[16];
   struct wildcat_fog_program fog_prog;
   float fog_scale, fog_bias;
   uint32_t fog_color;
   /*
    * ABI 1.35.  When the recognized single-unit texture environment folded the
    * primary colour into an FS constant, this is that slot; -1 otherwise.  It
    * is what lets wildcat_vbuf_flat_color find the colour in a GL_BLEND
    * program, which declares TWO vec4 constants and so defeats the lone-vec4
    * rule -- the same job fog_prog.frag_color_slot does for a fogged one.
    * Set by wildcat_vbuf_sync_texture, which runs first.
    */
   int texenv_primary_slot;
   /* ABI 1.52: the bound environment is the separate-specular MODULATE. */
   bool texenv_separate_specular;
   /* The two-unit REPLACE form's folded alpha: >= 0 names the FS constant
    * slot whose .w is the draw's whole colour, as (1,1,1,A).  The program
    * reads no vertex/current colour, so the pack loop must NOT either. */
   int two_unit_rgb_slot;
   int two_unit_alpha_slot;

   enum mesa_prim prim;
   unsigned vertex_size;   /**< bytes, as the draw module emits them */
   unsigned nr_vertices;
   void *vertex_buffer;
   unsigned vertex_buffer_size;

   bool warned_unsupported_prim;
   bool warned_framebuffer;
   bool warned_depth;
   bool warned_fragment;

   /* Where wildcat_vbuf_tex_find last found a resource: a hint, verified
    * against the full key like any slot, indexed by a hash of the resource
    * (or shared object).  A stale one costs the scan, never a wrong hit.
    * Last in the struct: placed before tex_cache it moved every hot field
    * after it and glwcscene, which never looks a texture up, ran 4-8% more
    * cycles for the same instructions. */
   uint16_t tex_hint[256];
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
   /* ABI 1.45: rectangles copied by the native engine copy. */
   unsigned hw_copies;
   unsigned hw_depth_copies;
   unsigned hw_depth_drawpixels;
   unsigned hw_stencil_copies;
   unsigned hw_stencil_drawpixels;
   unsigned hw_front_reads;
   /*
    * The GL 1.3 conformance gate in wildcat_draw_vbo() diverts a draw to
    * softpipe for one of six reasons.  It is counted per reason because the
    * two ownership reasons are STICKY -- once a resource is software-owned
    * every later draw against it follows, so a single unnecessary divert can
    * silently move a whole application onto the CPU.  Without these counters
    * that failure is invisible: the renderer string still says "native draw
    * submission" and only the frame rate shows it.
    *
    * RETIRED TERMS KEEP THEIR COUNTER.  soft_poly_stipple (ABI 1.33) and
    * soft_logicop / soft_stencil (ABI 1.34) now fire only against a kernel
    * older than the feature, or with WILDCAT_PSTIPPLE / WILDCAT_LOGICOP /
    * WILDCAT_STENCIL set to 0 -- which is the point: the fallback stays, and
    * one build can A/B the hardware against it.  A counter that rises on a
    * current kernel with the knobs at their default is a regression.
    */
   unsigned soft_logicop;
   unsigned soft_stencil;
   unsigned soft_poly_stipple;
   unsigned soft_second_color;
   unsigned soft_fog;
   /* ABI 1.32: fog dropped because the draw left the geometry path after the
    * gate had armed it.  See wildcat_vbuf_fragment_state; must stay zero. */
   unsigned soft_fog_declined;
   unsigned soft_blend_equation;
   /*
    * A two-sampler fragment program this driver cannot express.  Painting it
    * untextured -- which is what happened before -- is silently WRONG, not
    * merely unaccelerated: draw-pixel-with-texture read white where it asked
    * for 0.2,0,0.
    */
   unsigned soft_texture_program;
   unsigned soft_bitmap_fragment;
   /* C3: a cube sampler under a mipmapped min-filter.  No vendor hardware
    * path exists -- cubes are single-level on this silicon (Solaris forces
    * the cube's max-level field to 0 and allocates one level per face) --
    * so the draw renders on softpipe instead of sampling level 0 under a
    * filter GL says must minify. */
   unsigned soft_cube_mipmap;
   /* A two-sampler draw under a mipmapped min-filter where each unit cannot
    * carry its own chain (a kernel before ABI 1.94, or
    * WILDCAT_TWO_UNIT_MIPMAP=0): level 0 alone would be silently wrong. */
   unsigned soft_two_unit_mipmap;
   /* The same for a 3D texture without ABI 1.95. */
   unsigned soft_3d_mipmap;
   /* A cube under a mirrored wrap: the mirror is emulated by a reflected copy
    * and a coordinate scale, which a cube's direction vector cannot take. */
   unsigned soft_cube_mirror;
   /* A LOD bias without ABI 1.96, on a sampler it would change: it selects
    * the level, and the minification/magnification switch. */
   unsigned soft_lod_bias;
   unsigned soft_shader_depth;
   unsigned soft_samples_depth;
   unsigned soft_stencil_depth_equal;
   unsigned soft_hidden_unavailable;
   unsigned soft_owned_color;
   unsigned soft_owned_depth;
   /* The latch push-back after a divert (wildcat_vbuf_push_back). */
   unsigned push_color, push_color_failed;
   unsigned push_depth, push_depth_failed;
   int64_t push_ns;
   uint64_t push_pixels;
   unsigned untextured_draws;
   /* No COLOR varying and the constant colour could not be identified. */
   unsigned flat_color_unknown;
   unsigned untextured_oversize;
   unsigned draws_submitted;
   unsigned frames;
   unsigned tex_uploads;
   unsigned tex_hits;		/* resident, unchanged: no work at all */
   unsigned tex_engine_copies;	/* filled by the engine, never mapped */
   unsigned tex_shared_reuses;	/* shared buffer already filled this frame */
   /* ABI 1.67: re-uploads of only the rows a client wrote, and their bytes. */
   unsigned tex_row_updates;
   uint64_t tex_row_bytes;
   unsigned tex_rect_direct;	/* ABI 1.70 updates sent straight from the resource */
   /* ABI 1.92: uploads made in a native class narrower than RGBA8 (by
    * DRM_WILDCAT_TEX_FORMAT_*), the bytes they sent, and what the same texels
    * would have been as RGBA8. */
   /* ABI 1.93: programs read as GL_COMBINE, and two-sampler programs read
    * the same way (per shader variant). */
   unsigned texenv_combine_reads;
   unsigned texenv_two_unit_reads;
   /* ABI 1.94: two-unit texture syncs with a chain on either unit. */
   unsigned two_unit_mip_draws;
   /* ABI 1.97: copies into a texture made by the engine, and readbacks of
    * what they wrote before the CPU used it. */
   unsigned engine_copies, engine_copy_settles, engine_copy_settle_failed;
   unsigned tex_class_uploads;
   unsigned tex_class_format_uploads[8];
   uint64_t tex_class_bytes;
   uint64_t tex_blocks_peak;	/* the cs's, mirrored at each swap */
   uint64_t tex_class_rgba8_bytes;
   /* ABI 1.66 snapshots.  Producer: engine copies, frames whose readback
    * was skipped because a consumer samples the snapshot, software frames
    * uploaded into it, and ones it had to be invalidated for.  Consumer:
    * samplings straight from another file's snapshot. */
   unsigned snapshot_copies;
   unsigned snapshot_unstaged;
   unsigned snapshot_uploads;
   unsigned snapshot_invalidations;
   unsigned snapshot_binds;
   unsigned tex_evictions;
   unsigned tex_resident_failures;
   /* Hardware T&L: draws the geometry engine transformed, the triangles in
    * them, and the two ways a draw can decline it. */
   unsigned hwtl_draws;
   unsigned hwtl_triangles;
   unsigned pack_fast_triangles;	/* of those, packed by the fast loop */
   unsigned state_full, state_partial, state_skipped;	/* wildcat_cs_begin memo */
   unsigned hwtl_fallbacks;
   unsigned hwtl_bad_format;
   /* Vertex-shader probes actually run, against those a cached result served. */
   unsigned hwtl_probes;
   unsigned hwtl_probe_hits;
   /* Cache misses the token recogniser served without running the interpreter,
    * programs it was cross-checked against successfully, and programs where it
    * disagreed and was switched off.  See wc_hwtl_recognise(). */
   unsigned hwtl_reads;
   unsigned hwtl_verified;
   unsigned hwtl_read_rejected;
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
   /* Cross-call batching, likewise copied out of the cs at report time. */
   unsigned submit_count;
   unsigned batch_full_entries;
   unsigned batch_full_words;
   unsigned batch_boundary;
   unsigned batch_draws_max;
   unsigned bo_stalls;
   unsigned bo_words;
   /* Vertices whose texture coordinate carried a q != 1, i.e. draws that used
    * glTexCoord4f/TXP projectively.  See wildcat_vbuf_rcp_q(). */
   unsigned proj_texcoord_vertices;
   /* ABI 1.79: vertices with q != 1 sent projective, divided per fragment. */
   unsigned proj_texcoord_fragment;
   /* ABI 1.72: fast-packer triangles sent in a packed layout.  Last, so no
    * counter above moves. */
   unsigned pack_packed_triangles;
   /* Non-frame flushes: those that only submitted (glFlush and st/mesa's
    * own) and the glFinish ones that waited for the render-finished point. */
   unsigned flush_submits;
   unsigned flush_finishes;
   /* Filled quad lists and quad strips sent under their own begin headers,
    * and the vertices that saved against the triangle lists. */
   unsigned native_quad_draws;
   uint64_t native_quad_verts_saved;
   /* GL calls the engine took as several draws (wildcat_hwtl_draw_multi):
    * the calls, the draws they became, and the ranges of them handed back
    * after the first had been taken. */
   unsigned multi_calls;
   unsigned multi_draws;
   unsigned multi_handed_back;
   /* Line batches whose GL stipple the Cougar drew. */
   unsigned lines_stipple_hw;
   /* ABI 1.80: hardware T&L draws whose texture coordinate the engine
    * generated from object-linear planes / multiplied by a live texture
    * matrix. */
   unsigned hwtl_texgen_linear;
   unsigned hwtl_tex_matrix;
   /* Draw-module batches whose state wildcat_cs_begin refused: not drawn. */
   unsigned begin_refused;
   /* Hardware-T&L payloads the stream layer could not emit after packing:
    * the rest of that draw is not drawn. */
   unsigned hwtl_commit_failed;
} wildcat_drops;

/* The hardware-T&L fallback census: every wildcat_hwtl_fallback() reason is a
 * string literal, keyed here by pointer and counted, so the atexit report can
 * say WHY the fallbacks happened instead of only how many. */
enum { WC_HWTL_REASONS = 16 };
static const char *wc_hwtl_reason_str[WC_HWTL_REASONS];
static unsigned wc_hwtl_reason_count[WC_HWTL_REASONS];
static unsigned wc_hwtl_reason_n;
static unsigned wc_hwtl_reason_other;

/*
 * Why a fogged draw went to softpipe, keyed the same way: the fog gate in
 * wildcat_draw_vbo names the first test that failed -- the program, the fog
 * parameters, the modelview -- or the geometry path's own decline, whose
 * reason is in the hardware T&L census above.  The `fog=` divert counter says
 * how many; this says which wall each one hit.
 */
enum { WC_FOG_REASONS = 8 };
static const char *wc_fog_reason_str[WC_FOG_REASONS];
static unsigned wc_fog_reason_count[WC_FOG_REASONS];
static unsigned wc_fog_reason_n;

static void
wc_fog_reason_note(const char *reason)
{
   unsigned i;

   for (i = 0; i < wc_fog_reason_n; i++)
      if (wc_fog_reason_str[i] == reason) {
         wc_fog_reason_count[i]++;
         return;
      }
   if (wc_fog_reason_n < WC_FOG_REASONS) {
      wc_fog_reason_str[wc_fog_reason_n] = reason;
      wc_fog_reason_count[wc_fog_reason_n++] = 1;
   }
}

/* The CPU fixed-function T&L executor's counters; see wc_ffl below. */
static unsigned wc_ffl_runs, wc_ffl_verts, wc_ffl_poisoned;

static void wildcat_report_drops(void)
{
   /*
    * The divert counters are the Track A instrument, so a run that diverted
    * EVERYTHING has to report -- that is precisely when the counters matter, and
    * bailing on frames/draws alone hid them.  Found: fog-modes
    * diverts every draw and printed nothing at all.
    */
   if (!wildcat_drops.frames && !wildcat_drops.draws_submitted &&
       !wildcat_drops.hwtl_fallbacks && !wildcat_drops.soft_logicop &&
       !wildcat_drops.soft_stencil && !wildcat_drops.soft_poly_stipple &&
       !wildcat_drops.soft_second_color && !wildcat_drops.soft_fog &&
       !wildcat_drops.soft_fog_declined && !wildcat_drops.soft_blend_equation &&
       !wildcat_drops.soft_texture_program &&
       !wildcat_drops.soft_bitmap_fragment &&
       !wildcat_drops.soft_shader_depth &&
       !wildcat_drops.soft_samples_depth &&
       !wildcat_drops.soft_stencil_depth_equal &&
       !wildcat_drops.soft_hidden_unavailable &&
       !wildcat_drops.soft_owned_color &&
       !wildcat_drops.soft_owned_depth)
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
                   "hit), %u evictions, %u not-resident; shared buffers: "
                   "%u engine copies, %u reused within a frame\n",
                   wildcat_drops.tex_hits, wildcat_drops.tex_uploads,
                   looks ? 100.0 * wildcat_drops.tex_hits / looks : 0.0,
                   wildcat_drops.tex_evictions,
                   wildcat_drops.tex_resident_failures,
                   wildcat_drops.tex_engine_copies,
                   wildcat_drops.tex_shared_reuses);
      }
      if (wildcat_drops.engine_copies || wildcat_drops.engine_copy_settles ||
          wildcat_drops.engine_copy_settle_failed)
         mesa_logw("wildcat: %u copies into a texture on the engine, %u "
                   "read back for the CPU (%u failed)\n",
                   wildcat_drops.engine_copies,
                   wildcat_drops.engine_copy_settles,
                   wildcat_drops.engine_copy_settle_failed);
      if (wildcat_drops.two_unit_mip_draws)
         mesa_logw("wildcat: %u two-unit texture binds with a mip chain\n",
                   wildcat_drops.two_unit_mip_draws);
      if (wildcat_drops.texenv_combine_reads ||
          wildcat_drops.texenv_two_unit_reads)
         mesa_logw("wildcat: %u fragment programs read as GL_COMBINE, %u "
                   "two-unit programs read by what they compute\n",
                   wildcat_drops.texenv_combine_reads,
                   wildcat_drops.texenv_two_unit_reads);
      if (wildcat_drops.tex_blocks_peak)
         mesa_logw("wildcat: texture memory: peak %.2f MiB held (%llu "
                   "blocks of 2 KiB)\n",
                   wildcat_drops.tex_blocks_peak * 2048.0 / 1048576.0,
                   (unsigned long long)wildcat_drops.tex_blocks_peak);
      if (wildcat_drops.tex_class_uploads)
         mesa_logw("wildcat: %u texture uploads in a native texel format "
                   "(RGB5_A1 %u, RGBA4 %u, LA8 %u, RGB8 %u, A8 %u, L8 %u, "
                   "I8 %u): %.2f MiB sent instead of %.2f MiB as RGBA8\n",
                   wildcat_drops.tex_class_uploads,
                   wildcat_drops.tex_class_format_uploads[1],
                   wildcat_drops.tex_class_format_uploads[2],
                   wildcat_drops.tex_class_format_uploads[3],
                   wildcat_drops.tex_class_format_uploads[4],
                   wildcat_drops.tex_class_format_uploads[5],
                   wildcat_drops.tex_class_format_uploads[6],
                   wildcat_drops.tex_class_format_uploads[7],
                   wildcat_drops.tex_class_bytes / 1048576.0,
                   wildcat_drops.tex_class_rgba8_bytes / 1048576.0);
      if (wildcat_drops.tex_row_updates)
         mesa_logw("wildcat: %u texture updates sent only their written rows "
                   "(%.1f MiB), %u of them as a rectangle straight from the "
                   "resource\n", wildcat_drops.tex_row_updates,
                   wildcat_drops.tex_row_bytes / 1048576.0,
                   wildcat_drops.tex_rect_direct);
      if (wildcat_drops.snapshot_copies || wildcat_drops.snapshot_uploads ||
          wildcat_drops.snapshot_invalidations || wildcat_drops.snapshot_binds)
         mesa_logw("wildcat: snapshots: %u engine copies (%u frames not "
                   "staged), %u uploads, %u invalidated; %u samplings in "
                   "place\n",
                   wildcat_drops.snapshot_copies,
                   wildcat_drops.snapshot_unstaged,
                   wildcat_drops.snapshot_uploads,
                   wildcat_drops.snapshot_invalidations,
                   wildcat_drops.snapshot_binds);
      mesa_logw("wildcat: state blocks: %u full, %u without the core block, %u skipped (%.0f%% of draws sent less than the full block)\n",
                wildcat_drops.state_full, wildcat_drops.state_partial,
                wildcat_drops.state_skipped,
                100.0 * (wildcat_drops.state_partial + wildcat_drops.state_skipped) /
                MAX2(1u, wildcat_drops.state_full + wildcat_drops.state_partial +
                         wildcat_drops.state_skipped));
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
      if (wildcat_drops.native_quad_draws)
         mesa_logw("wildcat: %u quad draws native under their own begin "
                   "headers, %llu vertices fewer than triangle lists\n",
                   wildcat_drops.native_quad_draws,
                   (unsigned long long)wildcat_drops.native_quad_verts_saved);
      if (wildcat_drops.lines_stipple_hw)
         mesa_logw("wildcat: %u stippled line batches drawn with the "
                   "Cougar's own stipple\n", wildcat_drops.lines_stipple_hw);
      if (wildcat_drops.multi_calls)
         mesa_logw("wildcat: %u multi-draw, primitive-restart or instanced "
                   "calls taken as %u engine draws, %u ranges handed back\n",
                   wildcat_drops.multi_calls, wildcat_drops.multi_draws,
                   wildcat_drops.multi_handed_back);
      if (wildcat_drops.flush_submits || wildcat_drops.flush_finishes)
         mesa_logw("wildcat: non-frame flushes: %u submitted without a "
                   "wait, %u finished (glFinish)\n",
                   wildcat_drops.flush_submits,
                   wildcat_drops.flush_finishes);
   }
   mesa_logw("wildcat: hardware T&L: %u draws (%u triangles, %u by the fast packer, %u packed) on the geometry "
             "engine, %u fell back to the draw module, %u dropped for an "
             "undecodable vertex format; %u shader probes run, %u served "
             "from the cache (%.0f%% hit)\n",
             wildcat_drops.hwtl_draws, wildcat_drops.hwtl_triangles,
             wildcat_drops.pack_fast_triangles,
             wildcat_drops.pack_packed_triangles,
             wildcat_drops.hwtl_fallbacks, wildcat_drops.hwtl_bad_format,
             wildcat_drops.hwtl_probes, wildcat_drops.hwtl_probe_hits,
             (wildcat_drops.hwtl_probes + wildcat_drops.hwtl_probe_hits +
              wildcat_drops.hwtl_reads) ?
             100.0 * wildcat_drops.hwtl_probe_hits /
             (wildcat_drops.hwtl_probes + wildcat_drops.hwtl_probe_hits +
              wildcat_drops.hwtl_reads) : 0.0);
   if (wildcat_drops.hwtl_fallbacks) {
      unsigned ri;

      for (ri = 0; ri < wc_hwtl_reason_n; ri++)
         mesa_logw("wildcat:   fell back %u x: %s\n",
                   wc_hwtl_reason_count[ri], wc_hwtl_reason_str[ri]);
      if (wc_hwtl_reason_other)
         mesa_logw("wildcat:   fell back %u x: (more than %u distinct "
                   "reasons)\n", wc_hwtl_reason_other,
                   (unsigned)WC_HWTL_REASONS);
   }
   mesa_logw("wildcat: vertex-program reader: %u misses served from the "
             "tokens without interpreting, %u programs cross-checked against "
             "the interpreter and agreed, %u disagreed and are interpreted\n",
             wildcat_drops.hwtl_reads, wildcat_drops.hwtl_verified,
             wildcat_drops.hwtl_read_rejected);
   if (wc_ffl_runs || wc_ffl_poisoned)
      mesa_logw("wildcat: CPU T&L executor: %u batches (%u vertices) ran "
                "the C transcription instead of the interpreter; %u "
                "programs poisoned by the cross-check\n",
                wc_ffl_runs, wc_ffl_verts, wc_ffl_poisoned);
   if (wildcat_drops.submit_count)
      mesa_logw("wildcat: %u DRAW submissions for %u draws = %.1f draws each "
                "(largest %u); batch cut by entries=%u words=%u boundary=%u; "
                "%.2f submissions/frame\n",
                wildcat_drops.submit_count, wildcat_drops.hwtl_draws,
                (double)wildcat_drops.hwtl_draws / wildcat_drops.submit_count,
                wildcat_drops.batch_draws_max,
                wildcat_drops.batch_full_entries,
                wildcat_drops.batch_full_words,
                wildcat_drops.batch_boundary,
                wildcat_drops.frames ?
                (double)wildcat_drops.submit_count / wildcat_drops.frames : 0.0);
   if (wildcat_drops.submit_count)
      mesa_logw("wildcat: command arena %u KiB: %u of %u submissions stalled "
                "waiting for the engine to release the bytes they reuse "
                "(%.1f%%)\n",
                wildcat_drops.bo_words / 256u, wildcat_drops.bo_stalls,
                wildcat_drops.submit_count,
                100.0 * wildcat_drops.bo_stalls / wildcat_drops.submit_count);
   mesa_logw("wildcat: %u batches submitted; DROPPED prim=%u framebuffer=%u "
             "depth=%u fragment=%u scissor=%u; drawn-untextured: "
             "format=%u OVERSIZE=%u; hw-copies=%u hw-depth-copies=%u "
             "hw-depth-drawpixels=%u hw-stencil-copies=%u "
             "hw-stencil-drawpixels=%u "
             "front-readbacks=%u\n",
             wildcat_drops.draws_submitted, wildcat_drops.drops_prim,
             wildcat_drops.drops_framebuffer, wildcat_drops.drops_depth,
             wildcat_drops.drops_fragment, wildcat_drops.drops_scissor,
             wildcat_drops.untextured_draws,
             wildcat_drops.untextured_oversize,
             wildcat_drops.hw_copies, wildcat_drops.hw_depth_copies,
             wildcat_drops.hw_depth_drawpixels,
             wildcat_drops.hw_stencil_copies,
             wildcat_drops.hw_stencil_drawpixels,
             wildcat_drops.hw_front_reads);
   if (wildcat_drops.begin_refused)
      mesa_logw("wildcat: %u draw-module batches NOT DRAWN: the stream layer "
                "refused their state\n", wildcat_drops.begin_refused);
   if (wildcat_drops.hwtl_commit_failed)
      mesa_logw("wildcat: %u hardware T&L payloads NOT DRAWN: the stream "
                "layer could not emit them\n",
                wildcat_drops.hwtl_commit_failed);
   if (wildcat_drops.hwtl_texgen_linear || wildcat_drops.hwtl_tex_matrix)
      mesa_logw("wildcat: hardware T&L: %u draws with object-linear texgen "
                "planes and %u with a live texture matrix on the engine\n",
                wildcat_drops.hwtl_texgen_linear,
                wildcat_drops.hwtl_tex_matrix);
   if (wildcat_drops.proj_texcoord_fragment)
      mesa_logw("wildcat: projective texture coordinates: %u vertices with "
                "q != 1 sent as (s, t, r, q), divided per fragment\n",
                wildcat_drops.proj_texcoord_fragment);
   if (wildcat_drops.proj_texcoord_vertices)
      mesa_logw("wildcat: projective texture coordinates: %u vertices with "
                "q != 1, divided at the vertex (exact while q is constant "
                "across a primitive, an approximation if it is not)\n",
                wildcat_drops.proj_texcoord_vertices);
   if (wildcat_drops.soft_logicop || wildcat_drops.soft_stencil ||
       wildcat_drops.soft_poly_stipple || wildcat_drops.soft_second_color ||
       wildcat_drops.soft_fog || wildcat_drops.soft_blend_equation ||
       wildcat_drops.soft_texture_program ||
       wildcat_drops.soft_bitmap_fragment ||
       wildcat_drops.soft_cube_mipmap ||
       wildcat_drops.soft_two_unit_mipmap ||
       wildcat_drops.soft_3d_mipmap ||
       wildcat_drops.soft_cube_mirror ||
       wildcat_drops.soft_lod_bias ||
       wildcat_drops.soft_shader_depth || wildcat_drops.soft_samples_depth ||
       wildcat_drops.soft_stencil_depth_equal ||
       wildcat_drops.soft_hidden_unavailable ||
       wildcat_drops.soft_owned_color || wildcat_drops.soft_owned_depth ||
       wildcat_drops.soft_fog_declined)
      mesa_logw("wildcat: diverted to softpipe: logicop=%u stencil=%u "
                "poly-stipple=%u second-color=%u fog=%u blend-equation=%u "
                "texture-program=%u bitmap-fragment=%u "
                "cube-mipmap=%u two-unit-mipmap=%u "
                "3d-mipmap=%u cube-mirror=%u lod-bias=%u "
                "shader-depth=%u depth-sampler=%u stencil-depth-equal=%u "
                "hidden-unavailable=%u "
                "sw-owned-color=%u "
                "sw-owned-depth=%u; fog dropped on the draw module=%u\n",
                wildcat_drops.soft_logicop, wildcat_drops.soft_stencil,
                wildcat_drops.soft_poly_stipple,
                wildcat_drops.soft_second_color,
                wildcat_drops.soft_fog,
                wildcat_drops.soft_blend_equation,
                wildcat_drops.soft_texture_program,
                wildcat_drops.soft_bitmap_fragment,
                wildcat_drops.soft_cube_mipmap,
                wildcat_drops.soft_two_unit_mipmap,
                wildcat_drops.soft_3d_mipmap,
                wildcat_drops.soft_cube_mirror,
                wildcat_drops.soft_lod_bias,
                wildcat_drops.soft_shader_depth,
                wildcat_drops.soft_samples_depth,
                wildcat_drops.soft_stencil_depth_equal,
                wildcat_drops.soft_hidden_unavailable,
                wildcat_drops.soft_owned_color,
                wildcat_drops.soft_owned_depth,
                wildcat_drops.soft_fog_declined);
   for (unsigned fi = 0; fi < wc_fog_reason_n; fi++)
      mesa_logw("wildcat:   fog divert %u x: %s\n", wc_fog_reason_count[fi],
                wc_fog_reason_str[fi]);
   if (wildcat_drops.push_color || wildcat_drops.push_color_failed ||
       wildcat_drops.push_depth || wildcat_drops.push_depth_failed)
      mesa_logw("wildcat: pushed back after a divert: colour %u (%u failed), "
                "depth %u (%u failed), %.1f Mpixel, %.1f ms in all\n",
                wildcat_drops.push_color, wildcat_drops.push_color_failed,
                wildcat_drops.push_depth, wildcat_drops.push_depth_failed,
                wildcat_drops.push_pixels / 1e6,
                wildcat_drops.push_ns / 1e6);
}

static inline struct wildcat_vbuf_render *
wildcat_vbuf_render(struct vbuf_render *vbr)
{
   return (struct wildcat_vbuf_render *)(vbr);
}

static void wildcat_vbuf_destroy(struct vbuf_render *vbr);
static void wildcat_vbuf_sync_texture(struct wildcat_vbuf_render *wvr,
                                     enum mesa_prim prim);

/* draw->render temporarily points back at softpipe during a software render.
 * Keep the owning Wildcat context reachable by the nested pipe hooks on that
 * same thread until the native draw backend is restored. */
static thread_local struct wildcat_vbuf_render *wildcat_software_render_wvr;

/*
 * Recover the backend from a pipe_context.  The draw module owns it — it is
 * draw->render, which is what draw_set_render() installed — so no separate
 * per-context bookkeeping is normally needed.  The destroy hook identifies it
 * as ours rather than softpipe's.  The synchronous software-render exception is
 * carried in thread-local storage because draw->render is deliberately swapped
 * to softpipe's backend for that interval.
 */
static struct wildcat_vbuf_render *
wildcat_vbuf_from_pipe(struct pipe_context *pipe)
{
   struct draw_context *draw = softpipe_context(pipe)->draw;
   struct vbuf_render *render = draw ? draw->render : NULL;

   if (!render || render->destroy != wildcat_vbuf_destroy) {
      if (wildcat_software_render_wvr &&
          &wildcat_software_render_wvr->softpipe->pipe == pipe)
         return wildcat_software_render_wvr;
      return NULL;
   }
   return wildcat_vbuf_render(render);
}

enum wildcat_native_mode
wildcat_native_mode(void)
{
   static int cached = -1;

   if (cached < 0) {
      /* Native draw submission is the default: a bare glxinfo/glxgears must
       * reach the hardware.  WILDCAT_NATIVE=0 keeps the softpipe bootstrap
       * for A/Bs; 2 is the bring-up stretch mode. */
      long value = debug_get_num_option("WILDCAT_NATIVE", WILDCAT_NATIVE_ON);

      if (value < WILDCAT_NATIVE_OFF || value > WILDCAT_NATIVE_FORCE)
         value = WILDCAT_NATIVE_ON;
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
 * Hardware fog.  ON by default since ABI 1.32; WILDCAT_FOG=0 forces the old
 * software divert, which is the A/B knob and the reference arm.
 *
 * It was off for one release, and the reason is worth keeping because it names
 * the shape of the bug.  The plumbing worked immediately -- the kernel accepted
 * the fog registers and the engine ran the draw -- but the PIXELS were wrong,
 * and three coordinate scales fitted against fog-modes got 1, 1 and 3 of its
 * five probes, each halving moving a REFLECTION point instead of converging.  A
 * fourth constant would have fitted that test and shipped a wrong mapping
 * looking right, so it was not fitted.
 *
 * The missing input was a matrix, not a constant.  __TC3ValidateModelView@
 * 0013a628 emits the combined MVP and then, iff fog is enabled, a SECOND matrix
 * -- the modelview alone -- because the engine derives the fog coordinate in EYE
 * space.  Send it (ABI 1.32, wc3c_emit_modelview) and the vendor's own
 * unmodified scale/bias becomes correct: the mapping that fitted WORST before is
 * the right one, which is the prediction that made this a derivation rather than
 * another fit.
 *
 * Measured by tests/probe/glwcfog.  piglit's fog-modes DOES reach this path and
 * is a real guard -- it caught fog being dropped on the draw module -- but it
 * cannot see the bug this ABI fixed: it is orthographic AND sets its fog range
 * equal to its depth range, so clip z, NDC z and eye distance are all affine in
 * each other there and every wrong coordinate looks right.  That is exactly how
 * three fitted scales each got some of its probes.  glwcfog is perspective with
 * a fog range different from its depth range: eight probes, hardware within one
 * 8-bit level of the software reference across the whole curve.
 */
/*
 * WILDCAT_USER_CLIP=0 keeps user clip planes on the draw module (the CPU
 * clipper) for an A/B; the default is the geometry engine (ABI 1.42).
 */
static bool
wildcat_user_clip_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_USER_CLIP", true);
   return cached != 0;
}

/* ABI 1.43: glPolygonMode LINE/POINT on the geometry engine; 0 restores the
 * draw module's unfilled stage (which then draws hardware lines/points). */
static bool
wildcat_polygon_mode_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_POLYGON_MODE", true);
   return cached != 0;
}

static bool
wildcat_fog_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_FOG", true);
   return cached != 0;
}

/*
 * Hardware polygon stipple, ABI 1.33.  WILDCAT_PSTIPPLE=0 forces the old
 * software divert, which is the A/B knob and the reference arm.
 *
 * The mask format is not a guess: bit b of stipple word r is the pixel at
 * x = b, and a set bit draws.  Both vendor drivers copy their stored mask into
 * the 0x67 frame verbatim and they run on opposite-endian hosts, so the two of
 * them together pin the wire word rather than a byte order -- RHEL3 reverses
 * the bits of every byte on unpack and reads the word back little-endian,
 * Solaris keeps the bitmap MSB-first and reverses the whole word on the way
 * out, and both land on x = bit index.  What neither of them says is which
 * hardware pixel row 0 lands on, because neither compensates for anything:
 * they leave the register's phase field zero and send the rows in order.  That
 * half is measured, by tests/probe/glwcstipple.
 */
/*
 * GL line stipple on independent GL_LINES by the Cougar (CG_LNCTRL's
 * 0x40000f00 enable, the factor in bits [20:13], the pattern in CG_LNSTPAT --
 * __C3ValidateRasterizationRegisters@00102f30) instead of the draw module's
 * stage, which cuts each line into its "on" runs on the CPU.  The Cougar
 * restarts the counter at every segment of a GL_LINES packet, as GL does for
 * independent lines (glwclstipple, measured with a 12-pixel first segment).
 * Strips and loops keep the stage: the draw module hands this backend their
 * segments one by one, so the counter's phase across a joint is only right on
 * the CPU.  Not for smooth lines: the stage cuts a dash at a fractional
 * position and the smooth line's end coverage feathers it, where the Cougar's
 * stipple switches whole pixels (Piglit line-smooth-stipple probes the
 * feathered ends).  Not under multisampling (unmeasured there).
 * WILDCAT_LINE_STIPPLE_HW=0 keeps every stippled line on the stage.
 */
static bool
wildcat_line_stipple_hw_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_LINE_STIPPLE_HW", true);
   return cached != 0;
}

static bool
wildcat_pstipple_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_PSTIPPLE", true);
   return cached != 0;
}

/*
 * Hardware colour logic operations, ABI 1.34.  WILDCAT_LOGICOP=0 forces the
 * softpipe fallback back on, which is the reference arm the pixel probe A/Bs
 * against on ONE build -- the same knob shape as WILDCAT_PSTIPPLE.
 */
static bool
wildcat_logicop_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_LOGICOP", true);
   return cached != 0;
}

/*
 * The read fixed-function texture environment, ABI 1.35.  WILDCAT_TEXENV=0
 * puts the whole single-unit path back on its pre-1.35 behaviour -- GL_MODULATE
 * with the base format guessed from the sampler view, plus the old
 * two-or-three-instruction GL_REPLACE special case, which that guess reproduces
 * because it also forced RGBA -- and is the reference arm probe/glwctexenv A/Bs
 * against on ONE build.
 */
static bool
wildcat_texenv_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_TEXENV", true);
   return cached != 0;
}

/*
 * Hardware stencil test, ABI 1.34.
 *
 * Depth and stencil authority are separate even when Gallium packs them into
 * one resource.  wildcat_depth_readback_plan() snapshots which of the two
 * hardware planes is authoritative for each accepted map, and every supported
 * software consumer synchronises that map before touching the shadow.  A
 * stencil-only clear therefore does not need native depth ownership, and the
 * clear can omit softpipe's lazy stencil fill without a later write-map
 * revoking the ownership it just established.
 *
 * WILDCAT_STENCIL=0 remains the exact pre-1.34 reference arm.
 * docs/10-fragment-pipeline.md section 10.7.
 */
static bool
wildcat_stencil_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_STENCIL", true);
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
 * WILDCAT_SHADOW_COLOR=1 restores the unconditional software colour clear, so
 * the old and new behaviour can be A/B'd on one build and there is an escape
 * hatch if a path turns out to depend on the shadow carrying the clear colour
 * without asking for it.
 *
 * The deferral it turns off is worth about 2% of a Quake III frame, measured as
 * an interleaved same-build A/B: 32.9 / 33.6 fps deferred against 32.7 / 32.5
 * filled.  It is kept, and made correct instead -- see struct
 * wildcat_shadow_clear, which is one deferral PER RESOURCE rather than one per
 * context.  A single slot lost the previous buffer's clear on every SwapBuffers.
 */
static bool
wildcat_shadow_color_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_SHADOW_COLOR", false);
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

/*
 * Where the colour goes when it is NOT a vertex attribute.
 *
 * glColor4f() with no colour array is a CONSTANT attribute, and Mesa folds it
 * into the fragment shader's constant buffer rather than emitting a COLOR
 * varying -- so the shader has no colour output at all.  This path used to
 * substitute opaque white, on the reasoning that white is GL's default current
 * colour.  It is, but only until the application calls glColor4f: after that,
 * white is simply the wrong colour.
 *
 * Quake II's damage flash (R_PolyBlend) is exactly this shape -- untextured,
 * blended, fullscreen, colour from glColor4f -- and it rendered as an opaque
 * WHITE screen instead of a red tint.
 *
 * Only a lone vec4 is claimed as the colour.  A bigger constant buffer means
 * the fixed-function fragment state put something else in there too, and which
 * vec4 is the colour is then not proven -- so keep white and count it rather
 * than pick one and be silently wrong.
 */
static void
wildcat_vbuf_flat_color(struct wildcat_vbuf_render *wvr, bool have_color)
{
   const struct tgsi_exec_consts_info *ci;

   wvr->flat_color[0] = wvr->flat_color[1] = 1.0f;
   wvr->flat_color[2] = wvr->flat_color[3] = 1.0f;
   if (have_color)
      return;

   ci = &wvr->softpipe->mapped_constants[MESA_SHADER_FRAGMENT][0];
   /*
    * The two-unit REPLACE form: the whole colour is (1,1,1,A) with A the
    * named FS constant's .w -- the program has no colour varying at all, so
    * have_color can never be set on this path.
    */
   if (wvr->two_unit_alpha_slot >= 0) {
      if (ci->ptr && ci->size >= (unsigned)(wvr->two_unit_alpha_slot + 1) *
                                 4 * sizeof(float))
         wvr->flat_color[3] =
            ((const float *)ci->ptr)[wvr->two_unit_alpha_slot * 4 + 3];
      if (wvr->two_unit_rgb_slot >= 0 && ci->ptr &&
          ci->size >= (unsigned)(wvr->two_unit_rgb_slot + 1) *
                      4 * sizeof(float)) {
         const float *c =
            (const float *)ci->ptr + wvr->two_unit_rgb_slot * 4;

         wvr->flat_color[0] = c[0];
         wvr->flat_color[1] = c[1];
         wvr->flat_color[2] = c[2];
      }
      return;
   }
   /*
    * A fogged program has THREE vec4 constants, not one, so the lone-vec4 rule
    * below does not fire and the colour would silently come out white.  The
    * recognizer already named the slot that holds it.
    */
   if (wvr->fog_ok && wvr->fog_prog.frag_color_slot >= 0 &&
       ci->ptr && ci->size >= (unsigned)(wvr->fog_prog.frag_color_slot + 1) *
                              4 * sizeof(float)) {
      memcpy(wvr->flat_color,
             (const float *)ci->ptr + wvr->fog_prog.frag_color_slot * 4,
             4 * sizeof(float));
      return;
   }
   /*
    * Same situation, same answer, for a recognized texture environment: a
    * GL_BLEND program declares GL_TEXTURE_ENV_COLOR alongside the folded
    * primary colour, so the lone-vec4 rule below sees two and would keep
    * white.  The recognizer already named the slot.
    */
   if (wvr->texenv_primary_slot >= 0 &&
       ci->ptr && ci->size >= (unsigned)(wvr->texenv_primary_slot + 1) *
                              4 * sizeof(float)) {
      memcpy(wvr->flat_color,
             (const float *)ci->ptr + wvr->texenv_primary_slot * 4,
             4 * sizeof(float));
      return;
   }
   if (ci->ptr && ci->size == 4 * sizeof(float)) {
      memcpy(wvr->flat_color, ci->ptr, 4 * sizeof(float));
      if (wildcat_trace_enabled())
         mesa_logw("wildcat: flat colour %.4f %.4f %.4f %.4f from the lone "
                   "FS vec4 constant\n",
                   wvr->flat_color[0], wvr->flat_color[1],
                   wvr->flat_color[2], wvr->flat_color[3]);
      return;
   }
   wildcat_drops.flat_color_unknown++;
   if (!wvr->warned_flat_color) {
      wvr->warned_flat_color = true;
      mesa_logw("wildcat: no colour attribute and no lone vec4 constant "
                "(ptr %p, %u bytes) -- drawing white (further ones are "
                "counted, not logged)\n",
                (const void *)ci->ptr, ci->size);
   }
}

static const struct vertex_info *
wildcat_vbuf_get_vertex_info(struct vbuf_render *vbr)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_render(vbr);
   struct draw_context *draw = wvr->softpipe->draw;
   struct vertex_info *vinfo = &wvr->vinfo;
   int slot;

   /* The bounds pre-pass reads positions only, and must not sync (upload)
    * the textures of a draw that is about to be diverted anyway. */
   if (wvr->bounds_only) {
      vinfo->num_attribs = 0;
      slot = draw_find_shader_output(draw, TGSI_SEMANTIC_POSITION, 0);
      draw_emit_vertex_attr(vinfo, EMIT_4F, slot);
      draw_compute_vertex_size(vinfo);
      return vinfo;
   }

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

      wildcat_vbuf_sync_texture(wvr, wvr->prim);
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
    * One texture coordinate per live hardware unit, only while that unit is
    * bound.  The packers put the coordinates in the LEADING floats of the
    * hardware vertex, but the draw module's layout is ours to choose, so they
    * stay last here and wildcat_vbuf_pack_vertex moves them to the front -- in
    * hardware-unit order, which is the order both the packed ABI 1.24 layout and
    * the per-attribute ABI 1.25 stream expect.
    */
   wvr->have_texcoord[0] = wvr->have_texcoord[1] = false;
   for (unsigned u = 0; u < wvr->texture_units; u++) {
      slot = draw_find_shader_output(draw, TGSI_SEMANTIC_TEXCOORD,
                                     wvr->coord_index[u]);
      if (slot < 0)
         slot = draw_find_shader_output(draw, TGSI_SEMANTIC_GENERIC,
                                        wvr->coord_index[u]);
      if (slot >= 0) {
         wvr->have_texcoord[u] = true;
         wvr->coord_offset[u] = vinfo->num_attribs * 4u;
         draw_emit_vertex_attr(vinfo, EMIT_4F, slot);
      }
   }

   draw_compute_vertex_size(vinfo);

   /* Constant colour, when the shader has no COLOR varying; see there. */
   wildcat_vbuf_flat_color(wvr, wvr->have_color);
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: vertex_info %u attribs, %u dwords, colour %s, "
                "texcoord %s\n",
                vinfo->num_attribs, vinfo->size,
                wvr->have_color ? "present" : "absent",
                wvr->texture_units == 0 ? "none" :
                wvr->have_texcoord[0] && (wvr->texture_units < 2 ||
                                          wvr->have_texcoord[1]) ?
                   "present" : "partly absent");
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
wildcat_vbuf_native_msaa_eligible(struct wildcat_vbuf_render *wvr,
                                  const struct pipe_framebuffer_state *fb)
{
   const struct pipe_surface *color, *zs;
   unsigned sw, sh;

   if (!fb || wvr->cs.render_node ||
       wildcat_native_mode() != WILDCAT_NATIVE_ON ||
       !wvr->cs.msaa_supported || fb->nr_cbufs != 1 ||
       !fb->cbufs[0].texture ||
       !wildcat_screen_scanout(wvr->screen, &sw, &sh) ||
       !sw || !sh || fb->width != sw || fb->height != sh)
      return false;

   color = &fb->cbufs[0];
   if (color->level || color->first_layer || color->last_layer ||
       color->format != color->texture->format ||
       (color->texture->target != PIPE_TEXTURE_2D &&
        color->texture->target != PIPE_TEXTURE_RECT) ||
       color->texture->width0 != sw || color->texture->height0 != sh ||
       (color->texture->nr_samples != 4 &&
        color->texture->nr_samples != 8 &&
        color->texture->nr_samples != 16) ||
       (color->texture->nr_samples == 8 && !wvr->cs.msaa8_supported) ||
       (color->texture->nr_samples == 16 && !wvr->cs.msaa16_supported) ||
       color->texture->nr_storage_samples != color->texture->nr_samples ||
       !(color->texture->bind & PIPE_BIND_RENDER_TARGET))
      return false;
   if (color->format != PIPE_FORMAT_B8G8R8A8_UNORM &&
       color->format != PIPE_FORMAT_R8G8B8A8_UNORM &&
       color->format != PIPE_FORMAT_A8R8G8B8_UNORM &&
       color->format != PIPE_FORMAT_B8G8R8X8_UNORM &&
       color->format != PIPE_FORMAT_R8G8B8X8_UNORM &&
       color->format != PIPE_FORMAT_X8R8G8B8_UNORM)
      return false;

   zs = &fb->zsbuf;
   if (!zs->texture)
      return true;
   if (zs->level || zs->first_layer || zs->last_layer ||
       zs->format != zs->texture->format ||
       (zs->texture->target != PIPE_TEXTURE_2D &&
        zs->texture->target != PIPE_TEXTURE_RECT) ||
       zs->texture->width0 != sw || zs->texture->height0 != sh ||
       zs->texture->nr_samples != color->texture->nr_samples ||
       zs->texture->nr_storage_samples != color->texture->nr_samples)
      return false;
   switch (zs->format) {
   case PIPE_FORMAT_Z16_UNORM:
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_X8Z24_UNORM:
   case PIPE_FORMAT_Z32_UNORM:
      return true;
   default:
      return false;
   }
}

static bool
wildcat_vbuf_fb_is_offscreen(struct wildcat_vbuf_render *wvr,
                             const struct pipe_framebuffer_state *fb)
{
   struct pipe_resource *color;

   if (!fb || fb->nr_cbufs != 1 || !fb->cbufs[0].texture)
      return false;
   /* DRI's private four-sample attachment intentionally has no scanout bind,
    * but the actual storage is the kernel-owned native window store. */
   if (wildcat_vbuf_native_msaa_eligible(wvr, fb))
      return false;
   color = fb->cbufs[0].texture;
   /*
    * On a render node every drawable is offscreen, window or not.  There is no
    * display to be a display target OF: the client cannot select the display
    * target (ABI 1.57/1.58 refuse it) and cannot present (SWAP is refused), so
    * a window's colour buffer is storage like any other and renders into the
    * owned target.  Getting the result to the compositor is the winsys's job,
    * not the target's.
    */
   if (wvr->cs.render_node)
      return true;
   /* A GBM/DRI3 window may lack DISPLAY_TARGET but is SCANOUT or SHARED.
    * Ordinary FBO textures and the proven GLX pbuffer allocation carry
    * none of those presentation binds.  Keeping SHARED out also leaves DRI3
    * pixmaps isolated for B2 rather than enabling them accidentally here. */
   return !(color->bind & (PIPE_BIND_DISPLAY_TARGET |
                           PIPE_BIND_SCANOUT | PIPE_BIND_SHARED));
}

static bool
wildcat_vbuf_offscreen_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_A8R8G8B8_UNORM:
   case PIPE_FORMAT_X8R8G8B8_UNORM:
      return true;
   default:
      return false;
   }
}

/*
 * The offscreen target is deliberately narrow: one level-0, one-layer colour
 * attachment, with or without the device-global depth/stencil store.  Every
 * wider Gallium shape remains in softpipe until its storage and readback
 * lifetime is independently proved.
 * WILDCAT_NATIVE=2 retains the old scanout-stretch laboratory behaviour.
 */
/*
 * Say WHY, not just no.
 *
 * This predicate has eight ways to answer false and the caller only ever saw
 * "(software)".  Narrowing it by elimination from the outside cost two wrong
 * conclusions -- depth, then the feature bits -- before anyone thought to ask
 * the function.  One trace line ends that, and it costs nothing when the trace
 * is off, which is the same bargain docs/15-testing-and-instruments.md section 15.2.6 rule 4 asks for.
 */
#define WC_OFFSCREEN_NO(reason)                                               \
   do {                                                                       \
      if (wildcat_trace_enabled())                                            \
         mesa_logw("wildcat: offscreen ineligible: %s\n", (reason));          \
      return false;                                                           \
   } while (0)

static bool
wildcat_vbuf_offscreen_eligible(struct wildcat_vbuf_render *wvr,
                                const struct pipe_framebuffer_state *fb)
{
   const struct pipe_surface *cbuf;
   unsigned sw, sh;

   if (wildcat_native_mode() != WILDCAT_NATIVE_ON)
      WC_OFFSCREEN_NO("WILDCAT_NATIVE is not 1");
   if (!wvr->cs.offscreen_target_supported)
      WC_OFFSCREEN_NO("the kernel does not offer an explicit colour target");
   if (!wildcat_vbuf_fb_is_offscreen(wvr, fb))
      WC_OFFSCREEN_NO("the framebuffer is a presentation target, not offscreen");
   /*
    * The depth buffer is device-global and positioned by the modeset, not per
    * colour target.  glwcoffdepth validates depth, packed stencil, readback and
    * 200 leave/rebind transitions in both mixed and fully native rendering;
    * real Wayland games require this path.  Retain an environment opt-out for
    * fail-closed diagnosis without making the validated path opt-in.
    */
   if (fb->zsbuf.texture && !debug_get_bool_option("WILDCAT_OFFSCREEN_DEPTH",
                                                   true))
      WC_OFFSCREEN_NO("it has a depth/stencil attachment");
   if (fb->cbufs[0].texture->nr_samples > 1 ||
       fb->cbufs[0].texture->nr_storage_samples > 1)
      WC_OFFSCREEN_NO("it is multisampled");
   cbuf = &fb->cbufs[0];
   if (cbuf->level || cbuf->first_layer || cbuf->last_layer)
      WC_OFFSCREEN_NO("the colour surface is not level 0, layer 0");
   if (cbuf->format != cbuf->texture->format)
      WC_OFFSCREEN_NO("the surface format is a view of a different texture format");
   if (!wildcat_vbuf_offscreen_format(cbuf->format))
      WC_OFFSCREEN_NO("the colour format is not one of the 8888 shapes");
   /*
    * A render node has no scanout to be bounded by, and asking KMS is refused
    * there anyway.  The kernel's own target planner is the bound that matters:
    * RENDER_TARGET/CREATE validates the dimensions and refuses what will not
    * fit, and a refusal drops this frame back to softpipe rather than
    * rendering it wrong.
    */
   if (wvr->cs.render_node) {
      if (!fb->width || !fb->height)
         WC_OFFSCREEN_NO("zero-sized framebuffer");
      return true;
   }
   if (!wildcat_screen_scanout(wvr->screen, &sw, &sh))
      WC_OFFSCREEN_NO("nothing is scanning out");
   if (!fb->width || !fb->height)
      WC_OFFSCREEN_NO("zero-sized framebuffer");
   if (fb->width > sw || fb->height > sh)
      WC_OFFSCREEN_NO("larger than the scanout");
   return true;
}
#undef WC_OFFSCREEN_NO

static bool
wildcat_vbuf_fb_is_scanout(struct wildcat_vbuf_render *wvr)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   unsigned sw, sh;

   if (wvr->cs.offscreen_target || wildcat_vbuf_fb_is_offscreen(wvr, fb))
      return false;
   if (!wildcat_screen_scanout(wvr->screen, &sw, &sh))
      return false;
   return fb->width == sw && fb->height == sh;
}

/* A window-system drawable smaller than the screen: its colour attachment
 * carries a display-class bind and it is not the scanout itself.  These are
 * the drawables whose band must live in the hidden image (ABI 1.55). */
static bool
wildcat_vbuf_fb_is_windowed_display(struct wildcat_vbuf_render *wvr,
                                    const struct pipe_framebuffer_state *fb)
{
   const struct pipe_resource *color;
   unsigned sw, sh;

   if (wildcat_native_mode() != WILDCAT_NATIVE_ON || !fb || !fb->nr_cbufs)
      return false;
   color = fb->cbufs[0].texture;
   if (!color ||
       !(color->bind & (PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET)) ||
       wildcat_vbuf_fb_is_offscreen(wvr, fb))
      return false;
   if (!wildcat_screen_scanout(wvr->screen, &sw, &sh))
      return false;
   return fb->width != sw || fb->height != sh ||
          (wvr->cs.x11_client && !wvr->cs.double_buffered);
}

static bool
wildcat_vbuf_framebuffer_multisampled(const struct wildcat_vbuf_render *wvr);

static void
wildcat_vbuf_materialize_shadow_color_res(struct pipe_context *pipe,
                                          struct wildcat_vbuf_render *wvr,
                                          struct pipe_resource *res);

static void
wildcat_vbuf_freshen_resource(struct pipe_context *pipe,
                              struct wildcat_vbuf_render *wvr,
                              struct pipe_resource *resource,
                              unsigned level, unsigned layer);

static void
wildcat_accum_invalidate(struct wildcat_vbuf_render *wvr)
{
   if (wvr->accum_hw_valid)
      wildcat_cs_accum_release(&wvr->cs);
   wvr->accum_hw_valid = false;
}

/*
 * Where a GL framebuffer sits inside the one hardware render target, and how
 * window coordinates reach normalized device coordinates.
 *
 * The kernel binds the live scanout as the render target and validates our
 * viewport's window-extent word against it: wc3d_plan_target() sizes a single
 * kernel reservation from the display mode and there is no client-visible VRAM
 * allocator, so the target is never ours to choose.  A GL framebuffer that is
 * not the scanout therefore has to be placed inside that target, and there are
 * only two ways to do it:
 *
 *   SUB-RECTANGLE (the default, and the only pixel-exact one).  The framebuffer
 *   occupies target pixels 1:1, left-aligned and top-aligned in scanout row
 *   order -- which in the hardware's bottom-origin device space means the
 *   framebuffer's row 0 sits at bottom-origin row `y_off = target_h - fb_h`.
 *   Rasterization then lands on GL's own pixel grid, which is what any test
 *   that probes a pixel requires.  `map_width`/`map_height` are the target's,
 *   so normalization divides by the target and the placement is the y bias.
 *
 *   SCALED (WILDCAT_NATIVE=2 only).  The framebuffer is stretched over the
 *   whole target: normalization divides by the framebuffer and `y_off` is 0.
 *   Never pixel-exact -- a 1024x1024 framebuffer on a 1280x1024 screen has no
 *   1:1 correspondence at all -- so readback stays refused for it.  It exists
 *   because the bring-up probes (tests/probe/glnative*) verify by sampling
 *   IMAGE0 out of BAR0 at fixed screen points and rely on the stretch.
 *
 * Every consumer -- the vertex packer, the recovered hardware matrix, the
 * scissor and the readback -- derives its arithmetic from this one struct, and
 * for fb == scanout each of them reduces to exactly the arithmetic used before
 * sub-rectangle support existed (y_off is 0 and map == target == fb).  That is
 * what keeps the fullscreen case, and the byte-identical command streams the
 * oracle checks, unchanged.
 */
struct wildcat_vbuf_map {
   unsigned target_width, target_height;	/* the hardware render target */
   unsigned fb_width, fb_height;		/* what GL is drawing into */
   unsigned map_width, map_height;		/* NDC normalization denominators */
   unsigned y_off;			/* bottom-origin target row of fb row 0 */
   bool sub_rect;			/* 1:1, so pixel-exact and readable */
};

enum wildcat_vbuf_map_result {
   WC_MAP_OK,
   WC_MAP_NO_SCANOUT,		/* nothing is scanning out: no target at all */
   WC_MAP_EMPTY,		/* a zero-sized framebuffer */
   WC_MAP_TOO_BIG,		/* larger than the target, and not stretching */
   WC_MAP_OFFSCREEN_UNBOUND,	/* FBO must stay in softpipe */
   WC_MAP_MSAA_UNBOUND,		/* native store/resolver acquisition failed */
   WC_MAP_HIDDEN_UNBOUND,	/* windowed GL has no hidden-image lease */
};

/*
 * Work out the mapping.  Deliberately free of warnings and counters, like
 * wildcat_vbuf_fb_is_scanout(), so the readback path can ask the same question
 * the draw path asks without inflating the drop statistics.
 */
static enum wildcat_vbuf_map_result
wildcat_vbuf_map_compute(struct wildcat_vbuf_render *wvr,
                         struct wildcat_vbuf_map *map)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   unsigned scanout_width, scanout_height;
   bool stretch;

   if (!fb->width || !fb->height)
      return WC_MAP_EMPTY;
   if (wildcat_vbuf_framebuffer_multisampled(wvr) && !wvr->cs.msaa_active)
      return WC_MAP_MSAA_UNBOUND;

   if (wildcat_native_mode() == WILDCAT_NATIVE_ON &&
       wildcat_vbuf_fb_is_offscreen(wvr, fb)) {
      if (!wvr->cs.offscreen_target ||
          fb->width != wvr->cs.target_width ||
          fb->height != wvr->cs.target_height)
         return WC_MAP_OFFSCREEN_UNBOUND;
      map->target_width = wvr->cs.target_width;
      map->target_height = wvr->cs.target_height;
      map->fb_width = fb->width;
      map->fb_height = fb->height;
      map->map_width = map->target_width;
      map->map_height = map->target_height;
      map->y_off = 0;
      map->sub_rect = true;
      return WC_MAP_OK;
   }

   /* The screen's render image is device-global.  Without this file's
    * hidden-draw lease, a window-sized target can move from IMAGE1 to the
    * displayed IMAGE0 as other clients leave.  Its software resource is the
    * only safe destination until acquisition succeeds. */
   if (wildcat_vbuf_fb_is_windowed_display(wvr, fb) &&
       !wvr->cs.hidden_draw)
      return WC_MAP_HIDDEN_UNBOUND;

   if (!wildcat_screen_scanout(wvr->screen, &scanout_width, &scanout_height))
      return WC_MAP_NO_SCANOUT;

   /*
    * Stretch only when FORCE is set AND the framebuffer really differs: FORCE
    * on a fullscreen framebuffer must stay bit-identical to the default, or it
    * would lose its readback.
    */
   stretch = wildcat_native_mode() == WILDCAT_NATIVE_FORCE &&
             (fb->width != scanout_width || fb->height != scanout_height);
   if (!stretch &&
       (fb->width > scanout_width || fb->height > scanout_height))
      return WC_MAP_TOO_BIG;

   map->target_width = scanout_width;
   map->target_height = scanout_height;
   map->fb_width = fb->width;
   map->fb_height = fb->height;
   if (stretch) {
      map->sub_rect = false;
      map->map_width = fb->width;
      map->map_height = fb->height;
      map->y_off = 0;
   } else {
      map->sub_rect = true;
      map->map_width = scanout_width;
      map->map_height = scanout_height;
      map->y_off = scanout_height - fb->height;
   }
   return WC_MAP_OK;
}

static bool
wildcat_vbuf_target(struct wildcat_vbuf_render *wvr,
                    struct wildcat_vbuf_map *map)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;

   switch (wildcat_vbuf_map_compute(wvr, map)) {
   case WC_MAP_OK:
      return true;
   case WC_MAP_EMPTY:
      return false;
   case WC_MAP_HIDDEN_UNBOUND:
      return false;
   case WC_MAP_NO_SCANOUT:
      wildcat_drops.drops_framebuffer++;
      if (!wvr->warned_framebuffer) {
         wvr->warned_framebuffer = true;
         mesa_logw("wildcat: no CRTC is scanning out, so there is no render "
                   "target to draw into\n");
      }
      return false;
   case WC_MAP_TOO_BIG:
   case WC_MAP_OFFSCREEN_UNBOUND:
   case WC_MAP_MSAA_UNBOUND:
   default:
      /*
       * Larger than the target has nowhere to go.  Rendering only the part
       * that happens to fit would silently lose geometry, so drop it and say
       * so; FORCE stretches it onto the target instead.
       */
      wildcat_drops.drops_framebuffer++;
      if (!wvr->warned_framebuffer) {
         wvr->warned_framebuffer = true;
         if (wildcat_vbuf_framebuffer_multisampled(wvr) &&
             !wvr->cs.msaa_active)
            mesa_logw("wildcat: keeping an unowned multisample framebuffer "
                      "in softpipe\n");
         else if (wildcat_vbuf_fb_is_offscreen(wvr, fb))
            mesa_logw("wildcat: keeping unsupported or unbound offscreen "
                      "%ux%u framebuffer in softpipe\n",
                      fb->width, fb->height);
         else
            mesa_logw("wildcat: refusing native draw into a %ux%u "
                      "framebuffer; it does not fit in the render target "
                      "the kernel binds (set WILDCAT_NATIVE=2 to stretch "
                      "it onto the screen)\n", fb->width, fb->height);
      }
      return false;
   }
}

static bool
wildcat_vbuf_draw_writes_color(struct wildcat_vbuf_render *wvr)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   const struct pipe_blend_state *blend = wvr->softpipe->blend;
   unsigned mask = blend ? blend->rt[0].colormask : PIPE_MASK_RGBA;

   return fb->nr_cbufs && fb->cbufs[0].texture && mask;
}

static bool
wildcat_vbuf_draw_uses_depth(struct wildcat_vbuf_render *wvr)
{
   const struct softpipe_context *sp = wvr->softpipe;
   const struct pipe_depth_stencil_alpha_state *dsa = sp->depth_stencil;

   return sp->framebuffer.zsbuf.texture && dsa && dsa->depth_enabled;
}

static bool
wildcat_vbuf_draw_writes_depth(struct wildcat_vbuf_render *wvr)
{
   const struct pipe_depth_stencil_alpha_state *dsa =
      wvr->softpipe->depth_stencil;

   if (!wildcat_vbuf_draw_uses_depth(wvr))
      return false;
   return dsa->depth_writemask;
}

static bool
wildcat_vbuf_draw_uses_stencil(struct wildcat_vbuf_render *wvr)
{
   const struct softpipe_context *sp = wvr->softpipe;
   const struct pipe_depth_stencil_alpha_state *dsa = sp->depth_stencil;

   return sp->framebuffer.zsbuf.texture && dsa && dsa->stencil[0].enabled;
}

/* A stencil test writes whenever any of its three operations is not KEEP and
 * its write mask lets something through.  KEEP with a zero mask is a pure read,
 * which is what a masking pass does after it has built the mask. */
static bool
wildcat_vbuf_draw_writes_stencil(struct wildcat_vbuf_render *wvr)
{
   const struct pipe_depth_stencil_alpha_state *dsa =
      wvr->softpipe->depth_stencil;

   return wildcat_vbuf_draw_uses_stencil(wvr) && dsa->stencil[0].writemask &&
          (dsa->stencil[0].fail_op != PIPE_STENCIL_OP_KEEP ||
           dsa->stencil[0].zfail_op != PIPE_STENCIL_OP_KEEP ||
           dsa->stencil[0].zpass_op != PIPE_STENCIL_OP_KEEP);
}

static void
wildcat_vbuf_mark_native_color(struct wildcat_vbuf_render *wvr)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;

   if (fb->nr_cbufs && fb->cbufs[0].texture) {
      pipe_resource_reference(&wvr->native_color, fb->cbufs[0].texture);
      if (wvr->software_color == fb->cbufs[0].texture)
         pipe_resource_reference(&wvr->software_color, NULL);
   }
}

static void
wildcat_vbuf_mark_software_color(struct wildcat_vbuf_render *wvr,
                                 struct pipe_resource *resource)
{
   if (!resource)
      return;
   pipe_resource_reference(&wvr->software_color, resource);
   if (wvr->native_color == resource)
      pipe_resource_reference(&wvr->native_color, NULL);
}

static void
wildcat_vbuf_invalidate_native_color(struct wildcat_vbuf_render *wvr,
                                     struct pipe_resource *resource)
{
   if (!resource || wvr->native_color == resource)
      pipe_resource_reference(&wvr->native_color, NULL);
}

static void
wildcat_vbuf_mark_native_depth(struct wildcat_vbuf_render *wvr)
{
   struct pipe_resource *resource =
      wvr->softpipe->framebuffer.zsbuf.texture;

   if (resource) {
      pipe_resource_reference(&wvr->native_depth, resource);
      if (wvr->software_depth == resource)
         pipe_resource_reference(&wvr->software_depth, NULL);
   }
}

/*
 * The hardware wrote stencil into this resource, so its planes are now the
 * authority for the stencil half and a software consumer must read them back.
 */
static void
wildcat_vbuf_mark_native_stencil(struct wildcat_vbuf_render *wvr)
{
   struct pipe_resource *resource =
      wvr->softpipe->framebuffer.zsbuf.texture;

   if (resource)
      pipe_resource_reference(&wvr->native_stencil, resource);
}

static void
wildcat_vbuf_invalidate_native_stencil(struct wildcat_vbuf_render *wvr,
                                       struct pipe_resource *resource)
{
   if (!resource || wvr->native_stencil == resource)
      pipe_resource_reference(&wvr->native_stencil, NULL);
}

static void
wildcat_vbuf_mark_software_depth(struct wildcat_vbuf_render *wvr,
                                 struct pipe_resource *resource)
{
   if (!resource)
      return;
   pipe_resource_reference(&wvr->software_depth, resource);
   if (wvr->native_depth == resource)
      pipe_resource_reference(&wvr->native_depth, NULL);
}

static void
wildcat_vbuf_mark_software_stencil(struct wildcat_vbuf_render *wvr,
                                   struct pipe_resource *resource)
{
   if (!resource)
      return;
   wildcat_vbuf_invalidate_native_stencil(wvr, resource);
}

/* An untyped write-map of a packed ZS resource might modify either plane. */
static void
wildcat_vbuf_mark_software_zs(struct wildcat_vbuf_render *wvr,
                              struct pipe_resource *resource)
{
   wildcat_vbuf_mark_software_depth(wvr, resource);
   wildcat_vbuf_mark_software_stencil(wvr, resource);
}

static void
wildcat_vbuf_invalidate_native_depth(struct wildcat_vbuf_render *wvr,
                                     struct pipe_resource *resource)
{
   if (!resource || wvr->native_depth == resource)
      pipe_resource_reference(&wvr->native_depth, NULL);
}

static void
wildcat_vbuf_mark_native_outputs(struct wildcat_vbuf_render *wvr)
{
   if (wildcat_vbuf_draw_writes_color(wvr))
      wildcat_vbuf_mark_native_color(wvr);
   if (wildcat_vbuf_draw_writes_depth(wvr))
      wildcat_vbuf_mark_native_depth(wvr);
   /*
    * Stencil separately, and only for a draw that really writes it: an
    * operation that is not KEEP with a mask that lets something through.  A
    * draw that writes DEPTH says nothing about the stencil planes.
    */
   if (wildcat_vbuf_draw_writes_stencil(wvr))
      wildcat_vbuf_mark_native_stencil(wvr);
}

/*
 * enum pipe_logicop -> the X11 GX ROP code CG_DLCTRL selects (ABI 1.34).
 *
 * Gallium's enum is NOT in GX order -- it is CLEAR, NOR, AND_INVERTED,
 * COPY_INVERTED, ... -- so this is a real translation and not a cast.  (The two
 * happen to be bit reversals of each other, which is a tempting one-liner and
 * exactly the kind of coincidence that reads as a bug later; the table says
 * what it means.)
 */
static uint32_t
wildcat_vbuf_logicop(unsigned func)
{
   static const uint32_t rop[16] = {
      [PIPE_LOGICOP_CLEAR]         = WC3C_ROP_CLEAR,
      [PIPE_LOGICOP_NOR]           = WC3C_ROP_NOR,
      [PIPE_LOGICOP_AND_INVERTED]  = WC3C_ROP_AND_INVERTED,
      [PIPE_LOGICOP_COPY_INVERTED] = WC3C_ROP_COPY_INVERTED,
      [PIPE_LOGICOP_AND_REVERSE]   = WC3C_ROP_AND_REVERSE,
      [PIPE_LOGICOP_INVERT]        = WC3C_ROP_INVERT,
      [PIPE_LOGICOP_XOR]           = WC3C_ROP_XOR,
      [PIPE_LOGICOP_NAND]          = WC3C_ROP_NAND,
      [PIPE_LOGICOP_AND]           = WC3C_ROP_AND,
      [PIPE_LOGICOP_EQUIV]         = WC3C_ROP_EQUIV,
      [PIPE_LOGICOP_NOOP]          = WC3C_ROP_NOOP,
      [PIPE_LOGICOP_OR_INVERTED]   = WC3C_ROP_OR_INVERTED,
      [PIPE_LOGICOP_COPY]          = WC3C_ROP_COPY,
      [PIPE_LOGICOP_OR_REVERSE]    = WC3C_ROP_OR_REVERSE,
      [PIPE_LOGICOP_OR]            = WC3C_ROP_OR,
      [PIPE_LOGICOP_SET]           = WC3C_ROP_SET,
   };

   return func < 16 ? rop[func] : WC3C_ROP_COPY;
}

/*
 * enum pipe_stencil_op -> the three-bit CG_STENCTRL code, plus the wrap bit.
 *
 * The hardware has six codes and a per-stage wrap bit rather than eight codes,
 * so INCR_WRAP and DECR_WRAP are INCR/DECR with the bit -- which is why this
 * cannot be a cast either.  Every PIPE value maps; there is no fallback arm to
 * hide a future addition, and the caller range-checks.
 */
static uint32_t
wildcat_vbuf_stencil_op(unsigned op)
{
   switch (op) {
   case PIPE_STENCIL_OP_KEEP:      return WC3C_STENCIL_KEEP;
   case PIPE_STENCIL_OP_ZERO:      return WC3C_STENCIL_ZERO;
   case PIPE_STENCIL_OP_REPLACE:   return WC3C_STENCIL_REPLACE;
   case PIPE_STENCIL_OP_INCR:      return WC3C_STENCIL_INCR;
   case PIPE_STENCIL_OP_DECR:      return WC3C_STENCIL_DECR;
   case PIPE_STENCIL_OP_INCR_WRAP: return WC3C_STENCIL_INCR_WRAP;
   case PIPE_STENCIL_OP_DECR_WRAP: return WC3C_STENCIL_DECR_WRAP;
   case PIPE_STENCIL_OP_INVERT:    return WC3C_STENCIL_INVERT;
   default:                        return WC3C_STENCIL_KEEP;
   }
}

/* PIPE_TEX_WRAP_x -> __CGTextureWrapTable code.  Anything the hardware path
 * does not expose falls back to REPEAT, which is the GL default. */
static uint32_t
wildcat_vbuf_wrap(unsigned pipe_wrap)
{
   switch (pipe_wrap) {
   case PIPE_TEX_WRAP_CLAMP:
      return WC3C_TEXWRAP_CLAMP;
   case PIPE_TEX_WRAP_CLAMP_TO_EDGE:
      return WC3C_TEXWRAP_CLAMP_TO_EDGE;
   case PIPE_TEX_WRAP_CLAMP_TO_BORDER:
      return WC3C_TEXWRAP_CLAMP_TO_BORDER;
   case PIPE_TEX_WRAP_MIRROR_CLAMP:
      return WC3C_TEXWRAP_CLAMP;
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE:
      return WC3C_TEXWRAP_CLAMP_TO_EDGE;
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_BORDER:
      return WC3C_TEXWRAP_CLAMP_TO_BORDER;
   default:
      return WC3C_TEXWRAP_REPEAT;
   }
}

static bool
wildcat_vbuf_wrap_mirrored(unsigned pipe_wrap)
{
   return pipe_wrap == PIPE_TEX_WRAP_MIRROR_REPEAT ||
          pipe_wrap == PIPE_TEX_WRAP_MIRROR_CLAMP ||
          pipe_wrap == PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE ||
          pipe_wrap == PIPE_TEX_WRAP_MIRROR_CLAMP_TO_BORDER;
}

/*
 * Store/load a float's representation in a primitive payload, in the command
 * stream's LITTLE-ENDIAN byte order, without violating C's effective-type
 * aliasing rules.  fui/uif are Mesa's established union-based bitcasts.
 *
 * Little-endian here, not host order, because the payload is the only part of
 * the stream that is large: ~2250 of a Quake III submission's ~2340 words.
 * Packing it host-order means wildcat_cs_submit has to walk every one of those
 * words again to byte-swap it into the command buffer -- 7.8% of the frame,
 * measured, for a second pass over data that was just written.  Packing it
 * already-swapped makes that pass a memcpy of a contiguous span instead
 * (see wildcat_cs_submit), and costs nothing here: on sparc64 the swap is the
 * store instruction's own ASI, not an extra operation.
 *
 * The payload survives the emitter untouched -- wc3c_emit_primitive_iva moves
 * it with memcpy, and skips even that when the caller packed in place -- so no
 * float ever loads from these bytes and a byte pattern that is not a valid
 * float cannot be quieted into a different one.
 */
/*
 * STORE THE FLOAT REGISTER, NOT AN INTEGER COPY OF IT.
 *
 * `fui(value)` is free on most machines and is three memory operations here.
 * sparc64 has no register path from an FP register to an integer one, so a
 * value that was just COMPUTED in %f -- which every one of these is: positions
 * through the affine map, colours, texture coordinates -- has to go out through
 * the stack.  GCC emits exactly that, and the load is a store-to-load hazard on
 * the address written one instruction earlier:
 *
 *     st   %f8, [ %fp + 0x7fb ]        spill the result
 *     ld   [ %fp + 0x7fb ], %o4        read it back as an integer
 *     sta  %o4, [ %g2 ] #ASI_P_L       store it little-endian
 *
 * SPARC V9's alternate-space store takes a floating-point source register just
 * as happily as an integer one, so the whole sequence is one instruction:
 *
 *     sta  %f8, [ %g2 ] #ASI_P_L
 *
 * Measured on the blade over a map-and-pack loop shaped like this one's inner
 * loop: 31.04 ns per float against 19.36, a 1.60x speedup on the store, with
 * byte-identical output over 16384 floats.  wildcat_pack_float was 23% of
 * wildcat_hwtl_draw, itself 23% of an ioquake3 frame.
 *
 * The bits are the register's, not a converted value: a plain FP store does not
 * quiet a signalling NaN and does not renormalise a denormal.  Checked
 * explicitly against the integer path for 0x7f800001 (sNaN), 0x7fc00000 (qNaN),
 * 0x00000001 (denormal), 0xffffffff, 0x80000000 and 0x7f7fffff -- all identical.
 * Every caller passes a genuine float, so nothing reinterprets a bit pattern
 * through here in any case.
 */
static inline void
wildcat_pack_float(uint32_t *dst, float value)
{
#if UTIL_ARCH_BIG_ENDIAN && defined(__sparc__) && defined(__arch64__)
   __asm__ volatile("sta %0, [%1] 0x88" : : "f"(value), "r"(dst) : "memory");
#elif UTIL_ARCH_BIG_ENDIAN
   *dst = util_bswap32(fui(value));
#else
   *dst = fui(value);
#endif
}

/*
 * Store a word little-endian.  On sparc64 a value-based util_cpu_to_le32()
 * becomes an out-of-line __bswapsi2 call -- 17.7% of a render-node client's
 * samples when the colour readback used it per texel -- so let
 * ASI_PRIMARY_LITTLE reverse the bytes in the store instead, as
 * wildcat_store_le32() in wildcat_cs.c does for the command stream.
 */
static inline void
wildcat_vbuf_store_le32(uint32_t *dst, uint32_t value)
{
#if UTIL_ARCH_BIG_ENDIAN && defined(__sparc__) && defined(__arch64__)
   __asm__ volatile("stwa %0, [%1] 0x88" : : "r"(value), "r"(dst) : "memory");
#else
   *dst = util_cpu_to_le32(value);
#endif
}

static inline float
wildcat_packed_float(const uint32_t *src)
{
#if UTIL_ARCH_BIG_ENDIAN && defined(__sparc__) && defined(__arch64__)
   uint32_t v;

   __asm__ volatile("lduwa [%1] 0x88, %0" : "=r"(v) : "r"(src));
   return uif(v);
#elif UTIL_ARCH_BIG_ENDIAN
   return uif(util_bswap32(*src));
#else
   return uif(*src);
#endif
}

/* ABI 1.48's complex lit forms (multi-light, positional, attenuated) on the
 * geometry engine; WILDCAT_LIGHTING_COMPLEX=0 keeps them on the draw module
 * for a same-build A/B. */
static bool
wildcat_lighting_complex_enabled(void)
{
   static int v = -1;

   if (v < 0) {
      const char *e = getenv("WILDCAT_LIGHTING_COMPLEX");

      v = !e || !*e || *e != '0';
   }
   return v;
}

/*
 * ABI 1.74: fog beside lighting on the engine.  WILDCAT_LIT_FOG=0 is the
 * A/B: the lit fogged draw then declines the geometry path and, because fog
 * cannot survive the draw module, diverts to softpipe as it did before.
 */
static bool
wildcat_lit_fog_enabled(void)
{
   static int v = -1;

   if (v < 0) {
      const char *e = getenv("WILDCAT_LIT_FOG");

      v = !e || !*e || *e != '0';
   }
   return v;
}

/*
 * ABI 1.75: GL_FLAT on the Cougar, geometry-mode bit 0 (docs/09-geometry-
 * engine.md section 9.10.7).  1, the default, takes the flat draws that
 * replicating the provoking vertex cannot serve -- a lit colour that depends
 * on the vertex position.  0 is the A/B: those fall back to the draw module
 * again.  2 takes EVERY filled flat draw to the bit instead of replicating,
 * which is how tests/probe/glwcflat measures it on unlit primitives.
 */
static unsigned
wildcat_hw_flat_mode(void)
{
   static int v = -1;

   if (v < 0) {
      const char *e = getenv("WILDCAT_HW_FLAT");

      v = !e || !*e ? 1 : atoi(e);
      if (v < 0 || v > 2)
         v = 1;
   }
   return (unsigned)v;
}

/*
 * The corner of each emitted triangle whose colour the Cougar spreads under
 * the bit; the packer rotates the provoking vertex there.  Rotation keeps the
 * winding, so culling is untouched.  WILDCAT_HW_FLAT_CORNER overrides it --
 * the measuring arm.
 */
static unsigned
wildcat_hw_flat_corner(void)
{
   static int v = -1;

   if (v < 0) {
      const char *e = getenv("WILDCAT_HW_FLAT_CORNER");

      v = !e || !*e ? 2 : atoi(e);
      if (v < 0 || v > 2)
         v = 2;
   }
   return (unsigned)v;
}

/*
 * The modelview a lit fogged draw sends when the packer already hands the
 * engine EYE-space positions (wildcat_vbuf_read_lighting's pos_eye form):
 * the engine's fog distance is (modelview x vertex).z, and the vertex is
 * eye-space, so the register must be the identity.
 */
static const float wc_fog_identity_mv[16] = {
   1.0f, 0.0f, 0.0f, 0.0f,
   0.0f, 1.0f, 0.0f, 0.0f,
   0.0f, 0.0f, 1.0f, 0.0f,
   0.0f, 0.0f, 0.0f, 1.0f,
};

/* Ask the command-stream layer rather than restating its rule: it owns the
 * "four coordinate floats for two units" answer, and a second copy here is what
 * would drift. */
static unsigned
wildcat_vbuf_texcoord_count(const struct wildcat_vbuf_render *wvr)
{
   return wildcat_cs_texcoords(&wvr->cs);
}

static unsigned
wildcat_vbuf_hw_stride(const struct wildcat_vbuf_render *wvr, bool rgba)
{
   uint32_t stride, iva;

   /* ABI 1.91: the per-attribute payload with texgen's normal after the
    * colour, [s0 t0 s1 t1 | rgb(a) | n | xyz]. */
   if (wvr->cs.normals && wildcat_cs_units(&wvr->cs) == 2u)
      return 4u + (rgba ? 4u : 3u) + 3u + 3u;
   return (wvr->cs.normals ?
           wc3c_vertex_layout_normal(wildcat_vbuf_texcoord_count(wvr), rgba,
                                     &stride, &iva) :
           wc3c_vertex_layout(wildcat_vbuf_texcoord_count(wvr), rgba,
                              &stride, &iva)) ? stride : 0;
}

/* Pack one indexed vertex as RGB(A), then x,y,z, for the active IVA layout.
 *
 * inv_map_width/inv_map_height and y_bias come from struct wildcat_vbuf_map:
 * they normalize the draw module's window coordinates onto the hardware target,
 * placing the framebuffer where that map says it lives.  For a framebuffer that
 * IS the target both biases vanish and this is the original arithmetic. */
/*
 * The reciprocal of a texture coordinate's q, for the projective divide.
 *
 * GL's effective coordinate is s/q -- that is what glTexCoord4f's fourth
 * component and TGSI's TXP mean -- so the divide has to happen before the
 * power-of-two scale and bias the packers apply.  Ignoring q, which this driver
 * did until later, samples q times the intended coordinate.
 *
 * Dividing HERE, at the vertex, is EXACT whenever q is constant across the
 * primitive, and that is what projective GL 1.x code actually produces: piglit's
 * texwrap sets one q for a whole quad and pre-multiplies s and t by it
 * (texwrap.c:922-923, glTexCoord4f at :949-952).  It is an approximation only
 * when q differs between a primitive's vertices, because GL then wants the
 * interpolated s divided by the interpolated q, and there is nowhere
 * per-fragment in this pipeline to do that.
 *
 * Diverting such a draw to softpipe instead was considered and rejected.  A
 * divert marks the colour surface software-owned, and that ownership is sticky
 * (see the divert site and wvr->software_color), so a single projective draw
 * would move an entire application onto the CPU permanently.  An approximation
 * that is exact for everything anything actually draws is worth more than a
 * correctness win that costs the whole frame rate -- but the vertices are
 * counted, so a future projective fault is visible instead of silent.
 *
 * q == 0 leaves the coordinate undefined in GL; return 1 rather than hand an
 * infinity to the packer.
 */
static ALWAYS_INLINE float
wildcat_vbuf_rcp_q(float q)
{
   if (q == 1.0f)		/* q == 1 is all of Quake III: no divide */
      return 1.0f;
   /* Counted before the q == 0 bail, so a degenerate projective coordinate
    * still shows up as projective rather than as nothing at all. */
   wildcat_drops.proj_texcoord_vertices++;
   return q == 0.0f ? 1.0f : 1.0f / q;
}

/*
 * Whether some vertex of this batch carries a q other than 1 on the one 2D
 * unit -- the only case the projective layout serves (ABI 1.79).
 */
static ATTRIBUTE_NOINLINE bool
wildcat_vbuf_batch_projective(const struct wildcat_vbuf_render *wvr,
                              const uint16_t *indices, unsigned n)
{
   unsigned i;

   if (!wvr->cs.projective_supported || wvr->texture_units != 1 ||
       !wvr->have_texcoord[0] || !wildcat_cs_textured(&wvr->cs) ||
       wvr->cs.texture.target != WC3C_TEX_TARGET_2D)
      return false;
   for (i = 0; i < n; i++) {
      const float *v = (const float *)(
         (const uint8_t *)wvr->vertex_buffer +
         (size_t)indices[i] * wvr->vertex_size);

      if (v[wvr->coord_offset[0] + 3] != 1.0f)
         return true;
   }
   return false;
}

static void
wildcat_vbuf_pack_vertex(const struct wildcat_vbuf_render *wvr,
                         unsigned index, float inv_map_width,
                         float inv_map_height, float y_bias,
                         bool flip_y, bool rgba,
                         uint32_t *out)
{
   const float *v = (const float *)(
      (const uint8_t *)(wvr->vertex_buffer) +
      (size_t)index * wvr->vertex_size);
   const bool textured = wildcat_cs_textured(&wvr->cs);
   const unsigned texcoords = wildcat_vbuf_texcoord_count(wvr);
   const unsigned colour = texcoords;
   const unsigned position = colour + (rgba ? 4 : 3);

   if (textured) {
      /*
       * Attribute order in the draw module's vertex is position, colour, then
       * one coordinate per live unit; the hardware wants the coordinates first,
       * in hardware-unit order -- [s0,t0] for one unit and [s0,t0,s1,t1] for
       * two, which is the layout both the packed ABI 1.24 vertex and the
       * per-attribute ABI 1.25 stream take.  The scale maps GL's coordinate
       * space onto the power-of-two texture actually uploaded: w/pot_w for a
       * normalized 2D texture, 1/pot_w for a RECT one, whose coordinates arrive
       * in texels (see wildcat_vbuf_sync_texture_unit).
       */
      if (texcoords == 4 && wvr->texture_units == 1) {
         /* ABI 1.79: the projective (s, t, r, q), divided per fragment by
          * the rasterizer.  The POT scale and bias apply to s/q, so in
          * homogeneous form the bias is multiplied by q. */
         const float *c = v + wvr->coord_offset[0];
         const float q = wvr->have_texcoord[0] ? c[3] : 1.0f;

         if (q != 1.0f)
            wildcat_drops.proj_texcoord_fragment++;
         wildcat_pack_float(&out[0], wvr->have_texcoord[0] ?
                            c[0] * wvr->tex_s_scale[0] +
                            wvr->tex_s_bias[0] * q : wvr->tex_s_bias[0]);
         wildcat_pack_float(&out[1], wvr->have_texcoord[0] ?
                            c[1] * wvr->tex_t_scale[0] +
                            wvr->tex_t_bias[0] * q : wvr->tex_t_bias[0]);
         wildcat_pack_float(&out[2], wvr->have_texcoord[0] ? c[2] : 0.0f);
         wildcat_pack_float(&out[3], q);
      } else
      for (unsigned u = 0; u < wvr->texture_units; u++) {
         const float *c = v + wvr->coord_offset[u];
         const bool have = wvr->have_texcoord[u];
         /* s/q before the POT scale; see wildcat_vbuf_rcp_q(). */
         const float rq = have ? wildcat_vbuf_rcp_q(c[3]) : 1.0f;
         uint32_t *o = &out[u * 2u];

         wildcat_pack_float(&o[0], have ?
                            c[0] * rq * wvr->tex_s_scale[u] +
                            wvr->tex_s_bias[u] : wvr->tex_s_bias[u]);
         wildcat_pack_float(&o[1], have ?
                            c[1] * rq * wvr->tex_t_scale[u] +
                            wvr->tex_t_bias[u] : wvr->tex_t_bias[u]);
         /* Only a lone 3D/cube unit has a third component; two units are
          * 2D-only, so this cannot collide with unit 1's pair. */
         if (texcoords == 3)
            wildcat_pack_float(&o[2], have ?
                               c[2] * rq * wvr->tex_r_scale[u] +
                               wvr->tex_r_bias[u] : wvr->tex_r_bias[u]);
      }
   }
   out += colour;

   if (wvr->have_color) {
      wildcat_pack_float(&out[0], v[4]);
      wildcat_pack_float(&out[1], v[5]);
      wildcat_pack_float(&out[2], v[6]);
      if (rgba)
         wildcat_pack_float(&out[3],
                            wvr->bitmap_alpha_carrier ? 1.0f : v[7]);
   } else {
      /* No COLOR varying: the constant colour captured in vertex_info (see
       * there).  Defaults to white when it could not be identified. */
      wildcat_pack_float(&out[0], wvr->flat_color[0]);
      wildcat_pack_float(&out[1], wvr->flat_color[1]);
      wildcat_pack_float(&out[2], wvr->flat_color[2]);
      if (rgba)
         wildcat_pack_float(&out[3],
                            wvr->bitmap_alpha_carrier ? 1.0f :
                            wvr->flat_color[3]);
   }

   out -= colour;
   /*
    * x is left-aligned in the target, so it needs no bias.  y does: the
    * framebuffer's row 0 sits at bottom-origin target row y_bias.  When the
    * client flips y the row the draw module hands us is already measured from
    * the top of the framebuffer, which the sub-rectangle aligns with the top of
    * the target, so there the bias is already accounted for.
    */
   wildcat_pack_float(&out[position],
                      2.0f * v[0] * inv_map_width - 1.0f);
   wildcat_pack_float(&out[position + 1],
                      flip_y ? 1.0f - 2.0f * v[1] * inv_map_height
                             : 2.0f * (v[1] + y_bias) * inv_map_height - 1.0f);
   wildcat_pack_float(&out[position + 2], 2.0f * v[2] - 1.0f);
}

static bool
wildcat_vbuf_blend_factor(unsigned factor, bool alpha, bool allow_constant,
                          uint32_t *selector)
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
   case PIPE_BLENDFACTOR_CONST_COLOR:
      *selector = WC3C_BLEND_CONSTANT_COLOR;
      return allow_constant;
   case PIPE_BLENDFACTOR_INV_CONST_COLOR:
      *selector = WC3C_BLEND_INV_CONSTANT_COLOR;
      return allow_constant;
   case PIPE_BLENDFACTOR_CONST_ALPHA:
      *selector = WC3C_BLEND_CONSTANT_ALPHA;
      return allow_constant;
   case PIPE_BLENDFACTOR_INV_CONST_ALPHA:
      *selector = WC3C_BLEND_INV_CONSTANT_ALPHA;
      return allow_constant;
   default:
      /* SRC1 needs dual-source colour, which this milestone does not
       * expose. */
      return false;
   }
}

/*
 * Does the fragment program read a SECOND colour varying?
 *
 * The hardware vertex carries exactly one colour: the draw-module layout emits
 * TGSI_SEMANTIC_COLOR index 0 (falling back to BCOLOR when only the back-face
 * colour exists), and the per-attribute HW T&L stream has no second colour slot
 * either.  GL_SEPARATE_SPECULAR_COLOR makes st/mesa split lighting into a
 * primary colour and a secondary one that the fragment program adds AFTER
 * texturing, so a program that reads COLOR[1] cannot be expressed here at all --
 * and the failure is silent: the specular term is simply dropped.
 *
 * two-sided-lighting-separate-specular is that dropped term, measured: it wants
 * (1,1,0) and (1,0,1) and gets (0,1,0) and (0,0,1), i.e. exactly the primary
 * colour with the secondary contribution missing.  Diverting is the honest
 * answer until a second colour has a proven home in the vertex.
 */
static bool
wildcat_vbuf_fs_uses_second_color(const struct softpipe_context *sp)
{
   const struct tgsi_shader_info *info;

   if (!sp->fs_variant)
      return false;
   info = &sp->fs_variant->info;
   for (unsigned i = 0; i < info->num_inputs; i++)
      if (info->input_semantic_name[i] == TGSI_SEMANTIC_COLOR &&
          info->input_semantic_index[i] == 1)
         return true;
   return false;
}

/*
 * Does the fragment program read the FOG coordinate?
 *
 * GL fog is a per-fragment blend towards a fog colour, and st/mesa implements it
 * by lowering the whole computation into the fragment shader against a
 * VARYING_SLOT_FOGC input (st_nir_lower_fog.c).  This backend recognizes a fixed
 * set of fragment programs and has no fog term in any of them, so a fogged draw
 * is currently rasterized with the fog simply dropped -- which is not a subtle
 * error: fog-modes wants a black-to-white ramp and gets uniform white, every
 * probe, because the unfogged fragment colour is what lands.
 *
 * There is no fog register in this driver's proved fragment state, so diverting
 * is the honest answer.  It is the same trade already made for logic ops,
 * stencil, polygon stipple and the second colour: correct through softpipe
 * rather than fast and wrong.  An application that enables GL_FOG therefore
 * loses the hardware path for as long as it stays enabled, and the divert
 * counter below is how that becomes visible instead of mysterious.
 */
static bool
wildcat_vbuf_fs_uses_fog(const struct softpipe_context *sp)
{
   const struct tgsi_shader_info *info;
   bool fog = false;

   if (!sp->fs_variant)
      return false;
   info = &sp->fs_variant->info;
   for (unsigned i = 0; i < info->num_inputs; i++)
      if (info->input_semantic_name[i] == TGSI_SEMANTIC_FOG)
         fog = true;
   /*
    * The fog counterpart of the texture-program dump below.  The fog MODE and
    * its parameters are not pipe state -- st/mesa lowers the whole blend into
    * these tokens against STATE_FOG_PARAMS/STATE_FOG_COLOR constants -- so
    * reading the tokens is the only way to recover them, exactly as it is for a
    * two-unit texture environment.  The texture dump is gated on a non-zero
    * sampler mask, which an untextured fogged program never has, so it needs
    * its own gate here.
    */
   if (fog && sp->fs_variant->tokens &&
       debug_get_bool_option("WILDCAT_DUMP_FS", false)) {
      static bool dumped;

      if (!dumped) {
         dumped = true;
         mesa_logw("wildcat: FOGGED fragment program, %u inputs, %u "
                   "instructions, %u immediates, %u const buffers:\n",
                   sp->fs_variant->info.num_inputs,
                   sp->fs_variant->info.num_instructions,
                   sp->fs_variant->info.immediate_count,
                   sp->fs_variant->info.const_buffers_declared);
         tgsi_dump(sp->fs_variant->tokens, 0);
      }
   }
   return fog;
}

/*
 * The lowered GL_LINEAR fog programs, recognized from their tokens.
 *
 * Fog is not pipe state in Gallium: st/mesa lowers the entire blend into the
 * fragment program (st_nir_lower_fog.c) against STATE_FOG_PARAMS and
 * STATE_FOG_COLOR uniforms, so the MODE lives in the instruction sequence and
 * the parameters live in the constant buffer.  Reading the tokens is the only
 * way to recover them -- the same situation, and the same answer, as the
 * two-unit texture environment.
 *
 * The exact program, dumped with WILDCAT_DUMP_FS=1 from matrix_square_rotating
 * (GL_LINEAR, start 75, end 165) and re-dumped after the mesa
 * #15407 fix put the |fogc| here:
 *
 *   DCL IN[0].x, FOG, PERSPECTIVE
 *   DCL CONST[0][0..2]
 *   0: MAD_SAT TEMP[0].x, |IN[0].xxxx|, CONST[0][2].xxxx, CONST[0][2].yxxx
 *   1: LRP OUT[0].xyz, TEMP[0].xxxx, CONST[0][1].xyzx, CONST[0][0].xyzx
 *   2: MOV OUT[0].w, CONST[0][1].xxxw
 *   3: END
 *
 * A single saturating MAD is what makes this GL_LINEAR: f = sat(fogc*s + b).
 * GL_EXP and GL_EXP2 lower to an EX2 tail in the same place instead; every
 * recogniser below reads either at its fog stage (wc_fog_tail), and the mode
 * picks the ramp the driver uploads.
 *
 * This adds the two exact one-sampler GL_MODULATE shapes dumped by glwcfog:
 *
 *   MOV sample, texcoord; TXP sample, sample, SAMP[0], 2D
 *   MUL sample, sample, primary
 *   MAD_SAT factor.x, |fogc.x|, params.x, params.y
 *   LRP OUT.xyz, factor.x, sample.xyz, fog_colour.xyz
 *   MOV OUT.w, sample.w; END
 *
 * primary is either a constant (glColor outside glBegin) or COLOR[0]
 * (glColor inside it).
 *
 * Over an RGB (or LUMINANCE) texture st/mesa emits the RGB arm of the same
 * GL_MODULATE, exactly as it does unfogged (wildcat_vbuf_texenv_program's
 * table): the product is masked to .xyz and the alpha comes from the primary
 * colour.  Dumped from planet_asteroid_belt_bench's lit, textured, fogged
 * sphere (SOFTPIPE_DEBUG=fs, an RGB planet texture):
 *
 *   MOV TEMP[0], IN[2].xyxw ; TXP TEMP[0], TEMP[0], SAMP[0], 2D
 *   MUL TEMP[0].xyz, TEMP[0], IN[0]
 *   MAD_SAT TEMP[1].x, |IN[1].xxxx|, CONST[0][1].xxxx, CONST[0][1].yxxx
 *   LRP OUT[0].xyz, TEMP[1].xxxx, TEMP[0].xyzx, CONST[0][0].xyzx
 *   MOV OUT[0].w, IN[0].xxxw ; END
 *
 * The arm is reported in `base_rgb`, and the texture block then takes the
 * (GL_MODULATE, RGB) pair the unfogged reader would.  Nothing else is
 * accepted: different texture environments, base formats, samplers or fog
 * modes remain software draws.
 */

static bool
wildcat_fog_dst_is(const struct tgsi_full_dst_register *dst, unsigned file,
                   int index, unsigned mask)
{
   return dst->Register.File == file && dst->Register.Index == index &&
          !dst->Register.Indirect && !dst->Register.Dimension &&
          dst->Register.WriteMask == mask;
}

static bool
wildcat_fog_src_is(const struct tgsi_full_src_register *src, unsigned file,
                   int index, unsigned x, unsigned y, unsigned z, unsigned w)
{
   return src->Register.File == file && src->Register.Index == index &&
          !src->Register.Indirect && !src->Register.Negate &&
          !src->Register.Absolute &&
          (!src->Register.Dimension ||
           (file == TGSI_FILE_CONSTANT && !src->Dimension.Indirect &&
            src->Dimension.Index == 0)) &&
          src->Register.SwizzleX == x && src->Register.SwizzleY == y &&
          src->Register.SwizzleZ == z && src->Register.SwizzleW == w;
}

/*
 * The same, but the operand must carry the absolute-value modifier.  Since
 * the mesa #15407 fix, fixed-function fog computes its factor from |fogc|:
 * the vertex side hands over the SIGNED eye z and the abs happens here, per
 * fragment.  The modifier is required, not merely tolerated -- a factor MAD
 * on the raw coordinate is a signed-distance (NV GL_EYE_PLANE) or
 * user-coordinate fog, which is not what the hardware's eye-space fog
 * implements, so such a program keeps diverting.
 */
static bool
wildcat_fog_src_abs_is(const struct tgsi_full_src_register *src, unsigned file,
                       int index, unsigned x, unsigned y, unsigned z,
                       unsigned w)
{
   return src->Register.File == file && src->Register.Index == index &&
          !src->Register.Indirect && !src->Register.Negate &&
          src->Register.Absolute &&
          (!src->Register.Dimension ||
           (file == TGSI_FILE_CONSTANT && !src->Dimension.Indirect &&
            src->Dimension.Index == 0)) &&
          src->Register.SwizzleX == x && src->Register.SwizzleY == y &&
          src->Register.SwizzleZ == z && src->Register.SwizzleW == w;
}

/*
 * The exponential fog factors.  st/mesa lowers GL_EXP and GL_EXP2 to an EX2 of
 * the density-scaled |fogc| (st_nir_lower_fog.c) where GL_LINEAR is one
 * MAD_SAT, against the same STATE_FOG_PARAMS_OPTIMIZED vec4: .x/.y are the
 * linear pair, .z = density/ln 2 and .w = density/sqrt(ln 2).  Dumped with
 * SOFTPIPE_DEBUG=fs from glwcfog's exp, exp2, texexp2, litexp and
 * twounitexp2 arms -- the same tails in the untextured, textured, lit and
 * two-unit programs:
 *
 *   GL_EXP   MUL Tf.x, |IN[fog].xxxx|, C[p].zxxx
 *            EX2_SAT Tf.x, -Tf.xxxx
 *   GL_EXP2  MUL Tf.x, |IN[fog].xxxx|, C[p].wxxx
 *            MUL Tf.x, Tf.xxxx, Tf.xxxx
 *            EX2 Tf.x, -Tf.xxxx
 *
 * NIR drops the saturate from the EXP2 form: 2^-(x^2) is already in (0, 1],
 * as 2^-x is for x >= 0, so a saturate is accepted on either and changes
 * nothing.  The tail takes the place of the linear MAD_SAT, so every
 * recogniser reads it at its fog stage through these two calls and leaves
 * the rest of its program -- texture, modulate, LRP, alpha -- as it was.
 */
struct wc_fog_tail {
   unsigned mode;		/* WC3C_FOG_EXP or WC3C_FOG_EXP2 */
   int temp, params;
   unsigned step;		/* instructions read; 0 = not opened */
};

/* The opening MUL of an exponential tail. */
static bool
wc_fog_tail_open(struct wc_fog_tail *t, const struct tgsi_full_instruction *inst,
                 int fog_in)
{
   const struct tgsi_instruction *op = &inst->Instruction;
   const int p = inst->Src[1].Register.Index;

   if (op->Opcode != TGSI_OPCODE_MUL || op->Saturate ||
       op->NumDstRegs != 1 || op->NumSrcRegs != 2 ||
       inst->Dst[0].Register.Index < 0 ||
       !wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_TEMPORARY,
                           inst->Dst[0].Register.Index, TGSI_WRITEMASK_X) ||
       !wildcat_fog_src_abs_is(&inst->Src[0], TGSI_FILE_INPUT, fog_in,
                               TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                               TGSI_SWIZZLE_X, TGSI_SWIZZLE_X) ||
       p < 0)
      return false;
   if (wildcat_fog_src_is(&inst->Src[1], TGSI_FILE_CONSTANT, p,
                          TGSI_SWIZZLE_Z, TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                          TGSI_SWIZZLE_X))
      t->mode = WC3C_FOG_EXP;
   else if (wildcat_fog_src_is(&inst->Src[1], TGSI_FILE_CONSTANT, p,
                               TGSI_SWIZZLE_W, TGSI_SWIZZLE_X,
                               TGSI_SWIZZLE_X, TGSI_SWIZZLE_X))
      t->mode = WC3C_FOG_EXP2;
   else
      return false;
   t->temp = inst->Dst[0].Register.Index;
   t->params = p;
   t->step = 1;
   return true;
}

/* A later instruction of an opened tail: 1 = the tail is complete, 0 = it
 * continues, -1 = not this shape. */
static int
wc_fog_tail_next(struct wc_fog_tail *t, const struct tgsi_full_instruction *inst)
{
   const struct tgsi_instruction *op = &inst->Instruction;
   const struct tgsi_src_register *s0 = &inst->Src[0].Register;

   if (op->NumDstRegs != 1 ||
       !wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_TEMPORARY, t->temp,
                           TGSI_WRITEMASK_X))
      return -1;
   if (t->mode == WC3C_FOG_EXP2 && t->step == 1) {
      /* the square */
      if (op->Opcode != TGSI_OPCODE_MUL || op->Saturate ||
          op->NumSrcRegs != 2 ||
          !wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_TEMPORARY, t->temp,
                              TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                              TGSI_SWIZZLE_X, TGSI_SWIZZLE_X) ||
          !wildcat_fog_src_is(&inst->Src[1], TGSI_FILE_TEMPORARY, t->temp,
                              TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                              TGSI_SWIZZLE_X, TGSI_SWIZZLE_X))
         return -1;
      t->step = 2;
      return 0;
   }
   /* EX2 Tf.x, -Tf.xxxx */
   if (op->Opcode != TGSI_OPCODE_EX2 || op->NumSrcRegs != 1 ||
       s0->File != TGSI_FILE_TEMPORARY || s0->Index != t->temp ||
       s0->Indirect || s0->Dimension || !s0->Negate || s0->Absolute ||
       s0->SwizzleX != TGSI_SWIZZLE_X || s0->SwizzleY != TGSI_SWIZZLE_X ||
       s0->SwizzleZ != TGSI_SWIZZLE_X || s0->SwizzleW != TGSI_SWIZZLE_X)
      return -1;
   t->step++;
   return 1;
}

/*
 * How many instructions past the linear form a program carries for its fog
 * tail, read from the opcode counts: 0 for GL_LINEAR (one MAD), 1 for GL_EXP
 * and 2 for GL_EXP2 (one EX2, and one or two more MULs than the linear
 * program's `linear_muls`).  -1 for anything else.
 */
static int
wc_fog_tail_extra(const struct tgsi_shader_info *info, unsigned linear_muls)
{
   const unsigned mad = info->opcode_count[TGSI_OPCODE_MAD];
   const unsigned ex2 = info->opcode_count[TGSI_OPCODE_EX2];
   const unsigned mul = info->opcode_count[TGSI_OPCODE_MUL];

   if (mad == 1 && ex2 == 0 && mul == linear_muls)
      return 0;
   if (mad == 0 && ex2 == 1 && mul == linear_muls + 1)
      return 1;
   if (mad == 0 && ex2 == 1 && mul == linear_muls + 2)
      return 2;
   return -1;
}

static bool
wildcat_vbuf_textured_fog_program(
   const struct sp_fragment_shader_variant *fs,
   struct wildcat_fog_program *out)
{
   const struct tgsi_shader_info *info = &fs->info;
   struct tgsi_parse_context parse;
   unsigned instruction = 0;
   int color_in = -1, fog_in = -1, tex_in = -1;
   int sample_temp = -1, fog_temp = -1;
   bool match = true, direct = false, rgb_arm = false;
   struct wc_fog_tail tail = { 0 };
   /* The 2D program carries a coordinate MOV and so two MOVs; the 3D and
    * cube programs one.  The fog tail adds 0, 1 or 2 instructions. */
   const unsigned mov = info->opcode_count[TGSI_OPCODE_MOV];
   const int extra = wc_fog_tail_extra(info, 1);

   if (extra < 0 || (mov != 1 && mov != 2) ||
       info->num_instructions != (mov == 2 ? 7u : 6u) + (unsigned)extra)
      return false;
   if (info->processor != MESA_SHADER_FRAGMENT ||
       (info->num_inputs != 2 && info->num_inputs != 3) ||
       info->num_outputs != 1 ||
       info->output_semantic_name[0] != TGSI_SEMANTIC_COLOR ||
       info->output_semantic_index[0] != 0 ||
       info->samplers_declared != 1u ||
       info->const_buffers_declared != 1u ||
       info->immediate_count != 0 || info->uses_kill || info->writes_z ||
       info->indirect_files || info->dim_indirect_files ||
       /*
        * Seven instructions with a 2D sampler (a coordinate MOV first), six
        * with a 3D or cube sampler, which st/mesa feeds from the input
        * directly (dumped: `TXP TEMP[0], IN[1], SAMP[0], 3D` and
        * `TEX TEMP[0], IN[1].xyzz, SAMP[0], CUBE`).
        */
       info->opcode_count[TGSI_OPCODE_TXP] +
          info->opcode_count[TGSI_OPCODE_TEX] != 1 ||
       info->opcode_count[TGSI_OPCODE_LRP] != 1 ||
       info->opcode_count[TGSI_OPCODE_END] != 1)
      return false;

   for (unsigned i = 0; i < info->num_inputs; i++) {
      if (info->input_semantic_index[i] != 0)
         return false;
      switch (info->input_semantic_name[i]) {
      case TGSI_SEMANTIC_COLOR:
         if (color_in >= 0)
            return false;
         color_in = (int)i;
         break;
      case TGSI_SEMANTIC_FOG:
         if (fog_in >= 0)
            return false;
         fog_in = (int)i;
         break;
      case TGSI_SEMANTIC_TEXCOORD:
         if (tex_in >= 0)
            return false;
         tex_in = (int)i;
         break;
      default:
         return false;
      }
   }
   if (fog_in < 0 || tex_in < 0 ||
       info->num_inputs != (unsigned)(color_in >= 0 ? 3 : 2))
      return false;

   out->params_slot = -1;
   out->mode = WC3C_FOG_LINEAR;
   out->fog_color_slot = -1;
   out->frag_color_slot = -1;

   if (tgsi_parse_init(&parse, fs->tokens) != TGSI_PARSE_OK)
      return false;
   while (match && !tgsi_parse_end_of_tokens(&parse)) {
      const struct tgsi_full_instruction *inst;
      const struct tgsi_instruction *op;

      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;
      inst = &parse.FullToken.FullInstruction;
      op = &inst->Instruction;

      /*
       * A 3D or cube program has no coordinate MOV: its sampler instruction
       * comes first and reads the input.  Start such a program at stage 1 so
       * the sampler check below sees it, and remember it did so that the
       * stage can require the input-sourced form.
       */
      if (instruction == 0 && op->Opcode != TGSI_OPCODE_MOV) {
         direct = true;
         instruction = 1;
      }
      switch (instruction++) {
      case 0:
         /*
          * st/mesa's projective coordinate move for a 2D sampler: .xyxw
          * (z is dead).  Only the 2D program carries it.
          */
         match = op->Opcode == TGSI_OPCODE_MOV && !op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index >= 0 &&
                 wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_TEMPORARY,
                                    inst->Dst[0].Register.Index,
                                    TGSI_WRITEMASK_XYZW) &&
                 wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_INPUT, tex_in,
                                    TGSI_SWIZZLE_X, TGSI_SWIZZLE_Y,
                                    TGSI_SWIZZLE_X, TGSI_SWIZZLE_W);
         if (match)
            sample_temp = inst->Dst[0].Register.Index;
         break;
      case 1:
         /*
          * The sampler instruction, in one of the three exact shapes dumped:
          *   2D    TXP TEMP[s], TEMP[s],    SAMP[0], 2D    (after the MOV)
          *   3D    TXP TEMP[s], IN[tex],    SAMP[0], 3D    (direct)
          *   CUBE  TEX TEMP[s], IN[tex].xyzz, SAMP[0], CUBE (direct)
          * Any other pairing of opcode, source and target is a program this
          * recognizer has never seen and fails closed.
          */
         match = op->Texture && !op->Saturate &&
                 inst->Texture.NumOffsets == 0 &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index >= 0 &&
                 wildcat_fog_src_is(&inst->Src[1], TGSI_FILE_SAMPLER, 0,
                                    TGSI_SWIZZLE_X, TGSI_SWIZZLE_Y,
                                    TGSI_SWIZZLE_Z, TGSI_SWIZZLE_W);
         if (!match)
            break;
         if (!direct) {
            match = op->Opcode == TGSI_OPCODE_TXP &&
                    inst->Texture.Texture == TGSI_TEXTURE_2D &&
                    wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_TEMPORARY,
                                       sample_temp, TGSI_WRITEMASK_XYZW) &&
                    wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_TEMPORARY,
                                       sample_temp, TGSI_SWIZZLE_X,
                                       TGSI_SWIZZLE_Y, TGSI_SWIZZLE_Z,
                                       TGSI_SWIZZLE_W);
         } else {
            sample_temp = inst->Dst[0].Register.Index;
            match = wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_TEMPORARY,
                                       sample_temp, TGSI_WRITEMASK_XYZW) &&
                    ((op->Opcode == TGSI_OPCODE_TXP &&
                      inst->Texture.Texture == TGSI_TEXTURE_3D &&
                      wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_INPUT,
                                         tex_in, TGSI_SWIZZLE_X,
                                         TGSI_SWIZZLE_Y, TGSI_SWIZZLE_Z,
                                         TGSI_SWIZZLE_W)) ||
                     (op->Opcode == TGSI_OPCODE_TEX &&
                      inst->Texture.Texture == TGSI_TEXTURE_CUBE &&
                      wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_INPUT,
                                         tex_in, TGSI_SWIZZLE_X,
                                         TGSI_SWIZZLE_Y, TGSI_SWIZZLE_Z,
                                         TGSI_SWIZZLE_Z)));
         }
         break;
      case 2:
         /* Unmasked: the RGBA arm, alpha multiplied in.  Masked .xyz: the
          * RGB arm, whose alpha the MOV below takes from the primary. */
         rgb_arm = wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_TEMPORARY,
                                      sample_temp, TGSI_WRITEMASK_XYZ);
         match = op->Opcode == TGSI_OPCODE_MUL && !op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 (rgb_arm ||
                  wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_TEMPORARY,
                                     sample_temp, TGSI_WRITEMASK_XYZW)) &&
                 wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_TEMPORARY,
                                    sample_temp, TGSI_SWIZZLE_X,
                                    TGSI_SWIZZLE_Y, TGSI_SWIZZLE_Z,
                                    TGSI_SWIZZLE_W);
         if (!match)
            break;
         if (color_in >= 0) {
            match = wildcat_fog_src_is(&inst->Src[1], TGSI_FILE_INPUT,
                                       color_in, TGSI_SWIZZLE_X,
                                       TGSI_SWIZZLE_Y, TGSI_SWIZZLE_Z,
                                       TGSI_SWIZZLE_W);
         } else {
            match = inst->Src[1].Register.Index >= 0 &&
                    wildcat_fog_src_is(
                       &inst->Src[1], TGSI_FILE_CONSTANT,
                       inst->Src[1].Register.Index, TGSI_SWIZZLE_X,
                       TGSI_SWIZZLE_Y, TGSI_SWIZZLE_Z, TGSI_SWIZZLE_W);
            if (match)
               out->frag_color_slot = inst->Src[1].Register.Index;
         }
         break;
      case 3:
         /* The fog factor: GL_EXP / GL_EXP2's tail, or the linear MAD_SAT. */
         if (tail.step || op->Opcode == TGSI_OPCODE_MUL) {
            const int r = tail.step ? wc_fog_tail_next(&tail, inst) :
               (wc_fog_tail_open(&tail, inst, fog_in) &&
                tail.temp != sample_temp ? 0 : -1);

            match = r >= 0;
            if (r == 0)
               instruction--;
            else if (r == 1) {
               fog_temp = tail.temp;
               out->params_slot = tail.params;
               out->mode = tail.mode;
            }
            break;
         }
         out->mode = WC3C_FOG_LINEAR;
         match = op->Opcode == TGSI_OPCODE_MAD && op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 3 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index >= 0 &&
                 inst->Dst[0].Register.Index != sample_temp &&
                 wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_TEMPORARY,
                                    inst->Dst[0].Register.Index,
                                    TGSI_WRITEMASK_X) &&
                 wildcat_fog_src_abs_is(&inst->Src[0], TGSI_FILE_INPUT,
                                        fog_in,
                                        TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                                        TGSI_SWIZZLE_X, TGSI_SWIZZLE_X) &&
                 inst->Src[1].Register.Index >= 0 &&
                 wildcat_fog_src_is(
                    &inst->Src[1], TGSI_FILE_CONSTANT,
                    inst->Src[1].Register.Index, TGSI_SWIZZLE_X,
                    TGSI_SWIZZLE_X, TGSI_SWIZZLE_X, TGSI_SWIZZLE_X) &&
                 wildcat_fog_src_is(
                    &inst->Src[2], TGSI_FILE_CONSTANT,
                    inst->Src[1].Register.Index, TGSI_SWIZZLE_Y,
                    TGSI_SWIZZLE_X, TGSI_SWIZZLE_X, TGSI_SWIZZLE_X);
         if (match) {
            fog_temp = inst->Dst[0].Register.Index;
            out->params_slot = inst->Src[1].Register.Index;
         }
         break;
      case 4:
         match = op->Opcode == TGSI_OPCODE_LRP && !op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 3 &&
                 wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_OUTPUT, 0,
                                    TGSI_WRITEMASK_XYZ) &&
                 wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_TEMPORARY,
                                    fog_temp, TGSI_SWIZZLE_X,
                                    TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                                    TGSI_SWIZZLE_X) &&
                 wildcat_fog_src_is(&inst->Src[1], TGSI_FILE_TEMPORARY,
                                    sample_temp, TGSI_SWIZZLE_X,
                                    TGSI_SWIZZLE_Y, TGSI_SWIZZLE_Z,
                                    TGSI_SWIZZLE_X) &&
                 inst->Src[2].Register.Index >= 0 &&
                 wildcat_fog_src_is(
                    &inst->Src[2], TGSI_FILE_CONSTANT,
                    inst->Src[2].Register.Index, TGSI_SWIZZLE_X,
                    TGSI_SWIZZLE_Y, TGSI_SWIZZLE_Z, TGSI_SWIZZLE_X);
         if (match)
            out->fog_color_slot = inst->Src[2].Register.Index;
         break;
      case 5:
         match = op->Opcode == TGSI_OPCODE_MOV && !op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_OUTPUT, 0,
                                    TGSI_WRITEMASK_W) &&
                 (!rgb_arm ?
                  wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_TEMPORARY,
                                     sample_temp, TGSI_SWIZZLE_X,
                                     TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                                     TGSI_SWIZZLE_W) :
                  color_in >= 0 ?
                  wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_INPUT,
                                     color_in, TGSI_SWIZZLE_X,
                                     TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                                     TGSI_SWIZZLE_W) :
                  (out->frag_color_slot >= 0 &&
                   wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_CONSTANT,
                                      out->frag_color_slot, TGSI_SWIZZLE_X,
                                      TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                                      TGSI_SWIZZLE_W)));
         break;
      case 6:
         match = op->Opcode == TGSI_OPCODE_END && !op->Saturate &&
                 op->NumDstRegs == 0 && op->NumSrcRegs == 0;
         break;
      default:
         match = false;
         break;
      }
   }
   tgsi_parse_free(&parse);
   out->base_rgb = rgb_arm;
   if (out->mode != (extra == 0 ? WC3C_FOG_LINEAR :
                     extra == 1 ? WC3C_FOG_EXP : WC3C_FOG_EXP2))
      return false;
   return match && instruction == 7 && out->params_slot >= 0 &&
          out->fog_color_slot >= 0 &&
          (color_in >= 0 || out->frag_color_slot >= 0) &&
          out->params_slot != out->fog_color_slot &&
          (out->frag_color_slot < 0 ||
           (out->frag_color_slot != out->params_slot &&
            out->frag_color_slot != out->fog_color_slot));
}


/*
 * ABI 1.53: the two-unit GL_MODULATE program with the fog tail -- the shape
 * st builds for Quake III's lightmapped world under fog (host softpipe dump,
 * (the fog-selector factoring, confirmed):
 *
 *   0: MOV T0, IN[t0].xyxw          1: TXP T0, T0, SAMP[0], 2D
 *   2: MOV T1, IN[t1].xyxw          3: TXP T1, T1, SAMP[1], 2D
 *   4: MUL T0[.xyz], T0, IN[c]      unit 0 modulates the vertex colour
 *   5: MUL Tp.xyz, T1, T0           unit 1 modulates that -- into a TEMP
 *   6: MAD_SAT Tf.x, |IN[fog].x|, C[p].x, C[p].y
 *   7: LRP OUT[0].xyz, Tf.x, Tp.xyzx, C[fc].xyzx
 *   8: MOV OUT[0].w, T0.xxxw | IN[c].xxxw
 *   9: END
 *
 * i.e. wildcat_vbuf_two_unit_modulate_shader's two arms with the product
 * landing in a TEMP instead of OUT and the single-unit fog tail after it.
 * THE ALPHA PINS THE ARM exactly as it does unfogged: instruction 4 unmasked
 * and OUT.w from T0 is the RGBA arm (the blade's dump, RGBA
 * textures), masked .xyz and OUT.w from the vertex colour the RGB arm (host
 * dump, RGB textures -- Quake III's).  The engine fogs the two-unit product
 * the same way it fogs one unit once register 50 carries 0x88 (tests/wc3dfog
 * twounit), so the recognition reports the two-unit environment AND the fog
 * program.  The folded-constant-colour forms are not read yet and keep
 * diverting; everything not exactly this fails closed.
 */
static bool
wildcat_vbuf_two_unit_fog_program(const struct sp_fragment_shader_variant *fs,
                                  struct wildcat_fog_program *out)
{
   const struct tgsi_shader_info *info;
   struct tgsi_parse_context parse;
   unsigned instruction = 0, i;
   int color_in = -1, fog_in = -1, tex_in[2] = { -1, -1 };
   int temp[2] = { -1, -1 }, prod = -1, fog_temp = -1;
   bool match = true, rgba = false;
   struct wc_fog_tail tail = { 0 };
   int extra;

   if (!fs || !fs->tokens)
      return false;
   info = &fs->info;
   extra = wc_fog_tail_extra(info, 2);
   if (extra < 0 || info->num_instructions != 10u + (unsigned)extra)
      return false;
   if (info->processor != MESA_SHADER_FRAGMENT ||
       info->num_inputs != 4 || info->num_outputs != 1 ||
       info->output_semantic_name[0] != TGSI_SEMANTIC_COLOR ||
       info->output_semantic_index[0] != 0 ||
       info->samplers_declared != 0x3u ||
       info->const_buffers_declared != 1u ||
       info->immediate_count != 0 || info->uses_kill || info->writes_z ||
       info->indirect_files || info->dim_indirect_files ||
       info->opcode_count[TGSI_OPCODE_MOV] != 3 ||
       info->opcode_count[TGSI_OPCODE_TEX] +
             info->opcode_count[TGSI_OPCODE_TXP] != 2 ||
       info->opcode_count[TGSI_OPCODE_LRP] != 1 ||
       info->opcode_count[TGSI_OPCODE_END] != 1)
      return false;
   for (i = 0; i < info->num_inputs; i++) {
      switch (info->input_semantic_name[i]) {
      case TGSI_SEMANTIC_COLOR:
         if (color_in >= 0 || info->input_semantic_index[i] != 0)
            return false;
         color_in = (int)i;
         break;
      case TGSI_SEMANTIC_FOG:
         if (fog_in >= 0)
            return false;
         fog_in = (int)i;
         break;
      case TGSI_SEMANTIC_TEXCOORD:
         if (info->input_semantic_index[i] > 7)
            return false;
         /* the two coordinates, in the order the program reads them */
         break;
      default:
         return false;
      }
   }
   if (color_in < 0 || fog_in < 0)
      return false;

   out->params_slot = -1;
   out->mode = WC3C_FOG_LINEAR;
   out->fog_color_slot = -1;
   out->frag_color_slot = -1;
   out->two_unit = false;
   if (tgsi_parse_init(&parse, fs->tokens) != TGSI_PARSE_OK)
      return false;
   while (match && !tgsi_parse_end_of_tokens(&parse)) {
      const struct tgsi_full_instruction *inst;
      const struct tgsi_instruction *op;
      unsigned unit;

      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;
      inst = &parse.FullToken.FullInstruction;
      op = &inst->Instruction;
      switch (instruction++) {
      case 0:
      case 2:
         unit = instruction == 1u ? 0u : 1u;
         match = op->Opcode == TGSI_OPCODE_MOV && !op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
                 inst->Src[0].Register.File == TGSI_FILE_INPUT &&
                 inst->Src[0].Register.Index < (int)info->num_inputs &&
                 info->input_semantic_name[inst->Src[0].Register.Index] ==
                    TGSI_SEMANTIC_TEXCOORD &&
                 inst->Src[0].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 inst->Src[0].Register.SwizzleY == TGSI_SWIZZLE_Y &&
                 inst->Src[0].Register.SwizzleW == TGSI_SWIZZLE_W &&
                 !inst->Src[0].Register.Negate &&
                 !inst->Src[0].Register.Absolute;
         if (!match)
            break;
         temp[unit] = inst->Dst[0].Register.Index;
         tex_in[unit] = inst->Src[0].Register.Index;
         match = unit == 0u || (temp[1] != temp[0] && tex_in[1] != tex_in[0]);
         break;
      case 1:
      case 3:
         unit = instruction == 2u ? 0u : 1u;
         match = (op->Opcode == TGSI_OPCODE_TEX ||
                  op->Opcode == TGSI_OPCODE_TXP) && op->Texture &&
                 inst->Texture.Texture == TGSI_TEXTURE_2D &&
                 inst->Texture.NumOffsets == 0 &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == temp[unit] &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
                 wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_TEMPORARY,
                                    temp[unit], TGSI_SWIZZLE_X,
                                    TGSI_SWIZZLE_Y, TGSI_SWIZZLE_Z,
                                    TGSI_SWIZZLE_W) &&
                 inst->Src[1].Register.File == TGSI_FILE_SAMPLER &&
                 inst->Src[1].Register.Index == (int)unit;
         break;
      case 4:
         /* Unmasked = the RGBA arm (alpha multiplied in), .xyz = RGB. */
         rgba = inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW;
         match = op->Opcode == TGSI_OPCODE_MUL && !op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_TEMPORARY,
                                    temp[0], rgba ? TGSI_WRITEMASK_XYZW :
                                                    TGSI_WRITEMASK_XYZ) &&
                 wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_TEMPORARY,
                                    temp[0], TGSI_SWIZZLE_X, TGSI_SWIZZLE_Y,
                                    TGSI_SWIZZLE_Z, TGSI_SWIZZLE_W) &&
                 wildcat_fog_src_is(&inst->Src[1], TGSI_FILE_INPUT, color_in,
                                    TGSI_SWIZZLE_X, TGSI_SWIZZLE_Y,
                                    TGSI_SWIZZLE_Z, TGSI_SWIZZLE_W);
         break;
      case 5:
         /* The product lands in either temp; src1's dead 4th swizzle is
          * .w or .x depending on the arm. */
         prod = inst->Dst[0].Register.Index;
         match = op->Opcode == TGSI_OPCODE_MUL && !op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 (prod == temp[0] || prod == temp[1]) &&
                 wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_TEMPORARY,
                                    prod, TGSI_WRITEMASK_XYZ) &&
                 wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_TEMPORARY,
                                    temp[1], TGSI_SWIZZLE_X, TGSI_SWIZZLE_Y,
                                    TGSI_SWIZZLE_Z, TGSI_SWIZZLE_W) &&
                 (wildcat_fog_src_is(&inst->Src[1], TGSI_FILE_TEMPORARY,
                                     temp[0], TGSI_SWIZZLE_X, TGSI_SWIZZLE_Y,
                                     TGSI_SWIZZLE_Z, TGSI_SWIZZLE_X) ||
                  wildcat_fog_src_is(&inst->Src[1], TGSI_FILE_TEMPORARY,
                                     temp[0], TGSI_SWIZZLE_X, TGSI_SWIZZLE_Y,
                                     TGSI_SWIZZLE_Z, TGSI_SWIZZLE_W));
         break;
      case 6:
         /* The fog factor: GL_EXP / GL_EXP2's tail, or the linear MAD_SAT. */
         if (tail.step || op->Opcode == TGSI_OPCODE_MUL) {
            const int r = tail.step ? wc_fog_tail_next(&tail, inst) :
               (wc_fog_tail_open(&tail, inst, fog_in) &&
                tail.temp != temp[0] && tail.temp != temp[1] ? 0 : -1);

            match = r >= 0;
            if (r == 0)
               instruction--;
            else if (r == 1) {
               fog_temp = tail.temp;
               out->params_slot = tail.params;
               out->mode = tail.mode;
            }
            break;
         }
         out->mode = WC3C_FOG_LINEAR;
         match = op->Opcode == TGSI_OPCODE_MAD && op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 3 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index != temp[0] &&
                 inst->Dst[0].Register.Index != temp[1] &&
                 wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_TEMPORARY,
                                    inst->Dst[0].Register.Index,
                                    TGSI_WRITEMASK_X) &&
                 wildcat_fog_src_abs_is(&inst->Src[0], TGSI_FILE_INPUT,
                                        fog_in, TGSI_SWIZZLE_X,
                                        TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                                        TGSI_SWIZZLE_X) &&
                 inst->Src[1].Register.Index >= 0 &&
                 wildcat_fog_src_is(&inst->Src[1], TGSI_FILE_CONSTANT,
                                    inst->Src[1].Register.Index,
                                    TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                                    TGSI_SWIZZLE_X, TGSI_SWIZZLE_X) &&
                 wildcat_fog_src_is(&inst->Src[2], TGSI_FILE_CONSTANT,
                                    inst->Src[1].Register.Index,
                                    TGSI_SWIZZLE_Y, TGSI_SWIZZLE_X,
                                    TGSI_SWIZZLE_X, TGSI_SWIZZLE_X);
         if (match) {
            fog_temp = inst->Dst[0].Register.Index;
            out->params_slot = inst->Src[1].Register.Index;
         }
         break;
      case 7:
         match = op->Opcode == TGSI_OPCODE_LRP && !op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 3 &&
                 wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_OUTPUT, 0,
                                    TGSI_WRITEMASK_XYZ) &&
                 wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_TEMPORARY,
                                    fog_temp, TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                                    TGSI_SWIZZLE_X, TGSI_SWIZZLE_X) &&
                 wildcat_fog_src_is(&inst->Src[1], TGSI_FILE_TEMPORARY,
                                    prod, TGSI_SWIZZLE_X, TGSI_SWIZZLE_Y,
                                    TGSI_SWIZZLE_Z, TGSI_SWIZZLE_X) &&
                 inst->Src[2].Register.Index >= 0 &&
                 wildcat_fog_src_is(&inst->Src[2], TGSI_FILE_CONSTANT,
                                    inst->Src[2].Register.Index,
                                    TGSI_SWIZZLE_X, TGSI_SWIZZLE_Y,
                                    TGSI_SWIZZLE_Z, TGSI_SWIZZLE_X);
         if (match)
            out->fog_color_slot = inst->Src[2].Register.Index;
         break;
      case 8:
         /* RGBA: the alpha of unit 0's product; RGB: the vertex alpha. */
         match = op->Opcode == TGSI_OPCODE_MOV && !op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 wildcat_fog_dst_is(&inst->Dst[0], TGSI_FILE_OUTPUT, 0,
                                    TGSI_WRITEMASK_W) &&
                 (rgba ?
                  wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_TEMPORARY,
                                     temp[0], TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                                     TGSI_SWIZZLE_X, TGSI_SWIZZLE_W) :
                  wildcat_fog_src_is(&inst->Src[0], TGSI_FILE_INPUT, color_in,
                                     TGSI_SWIZZLE_X, TGSI_SWIZZLE_X,
                                     TGSI_SWIZZLE_X, TGSI_SWIZZLE_W));
         break;
      case 9:
         match = op->Opcode == TGSI_OPCODE_END;
         break;
      default:
         match = false;
         break;
      }
   }
   tgsi_parse_free(&parse);
   if (!match || instruction != 10 || out->params_slot < 0 ||
       out->fog_color_slot < 0 ||
       out->mode != (extra == 0 ? WC3C_FOG_LINEAR :
                     extra == 1 ? WC3C_FOG_EXP : WC3C_FOG_EXP2))
      return false;
   out->two_unit = true;
   out->coord_input[0] = (unsigned)tex_in[0];
   out->coord_input[1] = (unsigned)tex_in[1];
   out->base_rgb = !rgba;
   return true;
}

static bool
wildcat_vbuf_fog_program(const struct sp_fragment_shader_variant *fs,
                         struct wildcat_fog_program *out,
                         bool textured_fog_supported)
{
   const struct tgsi_shader_info *info;
   struct tgsi_parse_context parse;
   unsigned instruction = 0;
   int fog_in = -1, color_in = -1, extra;
   bool match = true;
   struct wc_fog_tail tail = { 0 };

   if (!fs || !fs->tokens)
      return false;
   info = &fs->info;
   out->two_unit = false;
   out->mode = WC3C_FOG_LINEAR;
   if (info->samplers_declared && !textured_fog_supported)
      return false;
   /* ABI 1.53: two samplers -- the two-unit MODULATE prefix. */
   if (info->samplers_declared == 0x3u)
      return wildcat_vbuf_two_unit_fog_program(fs, out);
   if (info->samplers_declared)
      return wildcat_vbuf_textured_fog_program(fs, out);
   /*
    * The untextured shape, in both colour forms: the fragment colour is a
    * CONSTANT (glColor outside glBegin -- matrix_square_rotating's dump
    * above, one FOG input) or the COLOR[0] VARYING (glColor inside glBegin,
    * or any LIT draw, whose colour is the vertex program's -- glwcfog's lit
    * arm dumped exactly the LRP below with IN[color].xyzx and OUT.w from
    * IN[color].xxxw, two inputs).  Only the LRP's second operand and the
    * alpha MOV's source differ.
    */
   if (info->processor != MESA_SHADER_FRAGMENT ||
       (info->num_inputs != 1 && info->num_inputs != 2) ||
       info->num_outputs != 1 ||
       info->output_semantic_name[0] != TGSI_SEMANTIC_COLOR ||
       info->output_semantic_index[0] != 0 ||
       info->samplers_declared != 0 ||
       info->immediate_count != 0 || info->uses_kill ||
       info->writes_z ||
       (extra = wc_fog_tail_extra(info, 0)) < 0 ||
       info->num_instructions != 4u + (unsigned)extra ||
       info->opcode_count[TGSI_OPCODE_LRP] != 1 ||
       info->opcode_count[TGSI_OPCODE_MOV] != 1 ||
       info->opcode_count[TGSI_OPCODE_END] != 1)
      return false;
   {
      unsigned i;

      for (i = 0; i < info->num_inputs; i++) {
         if (info->input_semantic_name[i] == TGSI_SEMANTIC_FOG && fog_in < 0)
            fog_in = (int)i;
         else if (info->input_semantic_name[i] == TGSI_SEMANTIC_COLOR &&
                  info->input_semantic_index[i] == 0 && color_in < 0)
            color_in = (int)i;
         else
            return false;
      }
   }
   if (fog_in < 0)
      return false;

   out->params_slot = -1;
   out->fog_color_slot = -1;
   out->frag_color_slot = -1;

   if (tgsi_parse_init(&parse, fs->tokens) != TGSI_PARSE_OK)
      return false;
   while (match && !tgsi_parse_end_of_tokens(&parse)) {
      const struct tgsi_full_instruction *inst;
      const struct tgsi_instruction *op;

      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;

      inst = &parse.FullToken.FullInstruction;
      op = &inst->Instruction;
      switch (instruction++) {
      case 0:
         /* GL_EXP / GL_EXP2: the exponential tail into TEMP[0]. */
         if (tail.step || op->Opcode == TGSI_OPCODE_MUL) {
            const int r = tail.step ? wc_fog_tail_next(&tail, inst) :
               (wc_fog_tail_open(&tail, inst, fog_in) && tail.temp == 0 ?
                0 : -1);

            match = r >= 0;
            if (r == 0)
               instruction--;
            else if (r == 1) {
               out->params_slot = tail.params;
               out->mode = tail.mode;
            }
            break;
         }
         /* f = saturate(|fogc| * params.x + params.y) -- the abs is the
          * per-fragment |eye z| of the mesa #15407 fix and is REQUIRED
          * (see wildcat_fog_src_abs_is). */
         match = op->Opcode == TGSI_OPCODE_MAD && op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 3 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == 0 &&
                 inst->Src[0].Register.File == TGSI_FILE_INPUT &&
                 inst->Src[0].Register.Index == fog_in &&
                 inst->Src[0].Register.Absolute &&
                 inst->Src[0].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 inst->Src[1].Register.File == TGSI_FILE_CONSTANT &&
                 inst->Src[1].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 inst->Src[2].Register.File == TGSI_FILE_CONSTANT &&
                 inst->Src[2].Register.SwizzleX == TGSI_SWIZZLE_Y &&
                 inst->Src[1].Register.Index == inst->Src[2].Register.Index &&
                 !inst->Src[0].Register.Negate &&
                 !inst->Src[1].Register.Negate &&
                 !inst->Src[2].Register.Negate;
         if (match)
            out->params_slot = inst->Src[1].Register.Index;
         break;
      case 1:
         /* OUT.xyz = lerp(f, fragment colour, fog colour); the fragment
          * colour is the constant or the COLOR[0] varying. */
         match = op->Opcode == TGSI_OPCODE_LRP && !op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 3 &&
                 inst->Dst[0].Register.File == TGSI_FILE_OUTPUT &&
                 inst->Dst[0].Register.Index == 0 &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZ &&
                 inst->Src[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[0].Register.Index == 0 &&
                 inst->Src[0].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 (color_in >= 0 ?
                  (inst->Src[1].Register.File == TGSI_FILE_INPUT &&
                   inst->Src[1].Register.Index == color_in) :
                  inst->Src[1].Register.File == TGSI_FILE_CONSTANT) &&
                 inst->Src[2].Register.File == TGSI_FILE_CONSTANT &&
                 inst->Src[1].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 inst->Src[1].Register.SwizzleY == TGSI_SWIZZLE_Y &&
                 inst->Src[1].Register.SwizzleZ == TGSI_SWIZZLE_Z &&
                 inst->Src[2].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 inst->Src[2].Register.SwizzleY == TGSI_SWIZZLE_Y &&
                 inst->Src[2].Register.SwizzleZ == TGSI_SWIZZLE_Z &&
                 !inst->Src[1].Register.Negate &&
                 !inst->Src[1].Register.Absolute &&
                 !inst->Src[2].Register.Negate;
         if (match) {
            if (color_in < 0)
               out->frag_color_slot = inst->Src[1].Register.Index;
            out->fog_color_slot = inst->Src[2].Register.Index;
         }
         break;
      case 2:
         /* Alpha passes through unfogged, which is what GL specifies. */
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_OUTPUT &&
                 inst->Dst[0].Register.Index == 0 &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_W &&
                 (color_in >= 0 ?
                  (inst->Src[0].Register.File == TGSI_FILE_INPUT &&
                   inst->Src[0].Register.Index == color_in) :
                  (inst->Src[0].Register.File == TGSI_FILE_CONSTANT &&
                   inst->Src[0].Register.Index == out->frag_color_slot)) &&
                 !inst->Src[0].Register.Negate &&
                 !inst->Src[0].Register.Absolute &&
                 inst->Src[0].Register.SwizzleW == TGSI_SWIZZLE_W;
         break;
      case 3:
         match = op->Opcode == TGSI_OPCODE_END;
         break;
      default:
         match = false;
         break;
      }
   }
   tgsi_parse_free(&parse);
   if (out->mode != (extra == 0 ? WC3C_FOG_LINEAR :
                     extra == 1 ? WC3C_FOG_EXP : WC3C_FOG_EXP2))
      return false;
   return match && instruction == 4 && out->params_slot >= 0 &&
          out->fog_color_slot >= 0 &&
          (color_in >= 0 || out->frag_color_slot >= 0) &&
          out->params_slot != out->fog_color_slot &&
          (out->frag_color_slot < 0 ||
           (out->frag_color_slot != out->params_slot &&
            out->frag_color_slot != out->fog_color_slot));
}

/*
 * Read the fog constants and convert them to what the hardware wants.
 *
 * The shader's factor is normalised: f = sat(|z|*Cs + Cb) with f = 1 unfogged.
 * The hardware coordinate is 16.16 over the ramp domain and counts the OTHER
 * way -- the LINEAR ramp is 1023 at coordinate 0 falling to 0 at 65536 -- so
 * with GL's f = (end-z)/(end-start):
 *
 *   Cs = -1/(end-start)      Cb = end/(end-start)
 *   scale = 65536/(end-start) = -65536*Cs
 *   bias  = -start*scale     = 65536*(1-Cb)
 *
 * The second identity uses start/(end-start) = Cb - 1.  Deriving scale and bias
 * from the constants directly avoids reconstructing start and end only to
 * divide by their difference again.
 */
static bool
wildcat_vbuf_fog_state(struct wildcat_vbuf_render *wvr,
                       const struct wildcat_fog_program *prog,
                       float *scale, float *bias, uint32_t *color)
{
   const struct tgsi_exec_consts_info *ci =
      &wvr->softpipe->mapped_constants[MESA_SHADER_FRAGMENT][0];
   unsigned need = (unsigned)(MAX3(prog->params_slot, prog->fog_color_slot,
                                   prog->frag_color_slot) + 1);
   const float *c;

   if (!ci->ptr || ci->size < need * 4 * sizeof(float))
      return false;
   c = (const float *)ci->ptr;

   /*
    * GL_EXP and GL_EXP2.  The program carries density/ln 2 in .z and
    * density/sqrt(ln 2) in .w (STATE_FOG_PARAMS_OPTIMIZED), and the
    * vendor's coordinate is 65536/6 x density over the EXP ramp and
    * 65536/2.5 x density over the EXP2 ramp, bias 0
    * (wc3c_fog_scale_bias, docs/09-geometry-engine.md section 9.15.2).
    */
   if (prog->mode == WC3C_FOG_EXP || prog->mode == WC3C_FOG_EXP2) {
      const float k = c[prog->params_slot * 4 +
                        (prog->mode == WC3C_FOG_EXP ? 2 : 3)];
      const float density = prog->mode == WC3C_FOG_EXP ?
         k * (float)M_LN2 : k * sqrtf((float)M_LN2);

      if (!isfinite(k) || k < 0.0f ||
          wc3c_fog_scale_bias(prog->mode, 0.0f, 0.0f, density, scale, bias))
         return false;
      *color = wc3c_pack_fog_color(&c[prog->fog_color_slot * 4]);
      return true;
   }

   /*
    * The vendor's own arithmetic, restored (ABI 1.32).
    *
    * __CGFogTableLinear@0022e2a0 computes scale = 65536/(end-start) and
    * bias = -start*scale, i.e. it maps the eye-space distance onto [0, 65536]
    * INCREASING with distance -- the ramp level is the weight on the fog
    * colour.  st/mesa's lowering carries the complement: its MAD_SAT computes
    * the GL fog factor f = (end - z)/(end - start), so
    *
    *    c.x = -1/(end-start)        c.y = end/(end-start)
    *
    * and the vendor's pair falls straight out of it:
    *
    *    scale = 65536/(end-start) = -65536 * c.x
    *    bias  = -start * scale    =  65536 * (1 - c.y)
    *
    * (start = end - (end-start) = (1 - c.y)/c.x.)
    *
    * Three fitted scales were tried against this before the modelview was
    * emitted -- 65536, 65536*f and 32768*f, reaching 1, 1 and 3 of fog-modes'
    * five probes -- and each halving moved a REFLECTION point instead of
    * converging, because the engine was deriving the coordinate from a
    * transformed z rather than eye space.  A fourth constant was deliberately
    * not fitted; the missing input was the matrix, and this is the form that
    * goes with it.  See docs/09-geometry-engine.md section 9.15.
    *
    * A GL_LINEAR range always has end > start, so c.x is strictly negative; a
    * zero or positive c.x is not a fog range this recogniser understands and
    * the draw diverts rather than dividing by it.
    */
   if (!(c[prog->params_slot * 4 + 0] < 0.0f) ||
       !isfinite(c[prog->params_slot * 4 + 0]) ||
       !isfinite(c[prog->params_slot * 4 + 1]))
      return false;
   *scale = -65536.0f * c[prog->params_slot * 4 + 0];
   *bias = 65536.0f * (1.0f - c[prog->params_slot * 4 + 1]);
   *color = wc3c_pack_fog_color(&c[prog->fog_color_slot * 4]);
   return true;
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
 * (__CGValidateGeometry@000fc48a; docs/10-fragment-pipeline.md section 10.11).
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
                     const struct wildcat_vbuf_map *map, bool flip_y,
                     const struct pipe_viewport_state *vp)
{
   const unsigned target_width = map->target_width;
   const unsigned target_height = map->target_height;
   const unsigned fb_width = map->fb_width;
   const unsigned fb_height = map->fb_height;
   const struct pipe_rasterizer_state *rast = wvr->softpipe->rasterizer;
   const struct pipe_scissor_state *sc;
   const bool partial = fb_width != target_width || fb_height != target_height;
   unsigned minx, miny, maxx, maxy;
   unsigned vminx = 0, vminy = 0, vmaxx = fb_width, vmaxy = fb_height;
   unsigned x0, y0, x1, y1;
   bool vp_clip = false;

   state->scissor = 0;
   if (!fb_width || !fb_height)
      return true;
   /*
    * Hardware T&L only (`vp` non-NULL): the VIEWPORT rectangle.  GL clips a
    * triangle to the clip volume, which maps onto the viewport, but the engine
    * clips only against its guard band and leaves the rest to the rasterizer --
    * so a viewport smaller than the framebuffer used to be painted past
    * (piglit triangle-guardband-viewport, once its vec4 rectangle reached the
    * engine).  The draw module clips to the viewport itself and passes NULL.
    * Rounded outwards, so no pixel inside the viewport is ever lost.
    */
   if (vp) {
      const float ax = fabsf(vp->scale[0]), ay = fabsf(vp->scale[1]);
      const float fx0 = floorf(vp->translate[0] - ax);
      const float fy0 = floorf(vp->translate[1] - ay);
      const float fx1 = ceilf(vp->translate[0] + ax);
      const float fy1 = ceilf(vp->translate[1] + ay);

      if (fx0 > 0.0f)
         vminx = fx0 < (float)fb_width ? (unsigned)fx0 : fb_width;
      if (fy0 > 0.0f)
         vminy = fy0 < (float)fb_height ? (unsigned)fy0 : fb_height;
      if (fx1 < (float)fb_width)
         vmaxx = fx1 > 0.0f ? (unsigned)fx1 : 0;
      if (fy1 < (float)fb_height)
         vmaxy = fy1 > 0.0f ? (unsigned)fy1 : 0;
      vp_clip = vminx || vminy || vmaxx < fb_width || vmaxy < fb_height;
   }
   /*
    * A framebuffer that occupies only part of the target must be scissored even
    * when GL_SCISSOR_TEST is off.  GL discards fragments outside the
    * framebuffer, and in the hardware-T&L path the hardware clips to its own
    * device volume -- the whole target -- so without this a primitive that
    * reaches past the framebuffer edge would be rasterized over the rest of the
    * screen instead of being dropped.  The draw-module path is already clipped
    * to the framebuffer, so there this is only belt and braces.
    */
   if (!partial && (!rast || !rast->scissor) && !vp_clip)
      return true;

   if (rast && rast->scissor) {
      sc = &wvr->softpipe->scissors[0];
      minx = MIN2(sc->minx, fb_width);
      maxx = MIN2(sc->maxx, fb_width);
      miny = MIN2(sc->miny, fb_height);
      maxy = MIN2(sc->maxy, fb_height);
   } else {
      minx = 0;
      maxx = fb_width;
      miny = 0;
      maxy = fb_height;
   }
   minx = MAX2(minx, vminx);
   miny = MAX2(miny, vminy);
   maxx = MIN2(maxx, vmaxx);
   maxy = MIN2(maxy, vmaxy);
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

   /*
    * Onto the target, then inclusive corners.  Dividing by map_width/height
    * scales for a stretched framebuffer and is the identity for a 1:1
    * sub-rectangle, where y_off is the placement instead; for a framebuffer
    * that is the target both are the original expression.
    */
   x0 = minx * target_width / map->map_width;
   y0 = miny * target_height / map->map_height + map->y_off;
   x1 = maxx * target_width / map->map_width;
   y1 = maxy * target_height / map->map_height + map->y_off;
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
wildcat_vbuf_color_buffer_has_alpha(struct wildcat_vbuf_render *wvr)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;

   return fb->nr_cbufs && fb->cbufs[0].texture &&
          util_format_has_alpha(fb->cbufs[0].texture->format);
}

/* __CGValidateFragmentRegisters' native mask: R is the low byte. */
static uint32_t
wildcat_vbuf_fragment_write_mask(unsigned mask, bool alpha_buffer)
{
   uint32_t native = 0;

   if (mask & PIPE_MASK_R)
      native |= 0x000000ff;
   if (mask & PIPE_MASK_G)
      native |= 0x0000ff00;
   if (mask & PIPE_MASK_B)
      native |= 0x00ff0000;
   if ((mask & PIPE_MASK_A) && alpha_buffer)
      native |= 0xff000000;
   if (!alpha_buffer)
      native |= 0xff000000;
   return native;
}

/* CLEAR UAPI mask: canonical AARRGGBB, converted to native by the kernel. */
static uint32_t
wildcat_vbuf_clear_write_mask(unsigned mask, bool alpha_buffer)
{
   uint32_t canonical = 0;

   if (mask & PIPE_MASK_R)
      canonical |= 0x00ff0000;
   if (mask & PIPE_MASK_G)
      canonical |= 0x0000ff00;
   if (mask & PIPE_MASK_B)
      canonical |= 0x000000ff;
   if ((mask & PIPE_MASK_A) && alpha_buffer)
      canonical |= 0xff000000;
   if (!alpha_buffer)
      canonical |= 0xff000000;
   return canonical;
}

static bool
wildcat_vbuf_framebuffer_multisampled(const struct wildcat_vbuf_render *wvr);

/* Execute a native accumulation operation.  Core Mesa journals successful
 * operations so it can rebuild its signed-16 buffer on a later fallback. */
static bool
wildcat_accum(struct pipe_context *pipe, enum pipe_accum_op op, float value,
              const float clear_color[4], unsigned x, unsigned y,
              unsigned width, unsigned height, bool flip_y)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);
   const struct pipe_framebuffer_state *fb;
   const struct pipe_surface *cbuf;
   struct wildcat_vbuf_map map = {0};
   int32_t clear_rgba[4] = {0};
   uint32_t drm_op, color_mask = 0;
   unsigned hw_y;
   bool alpha_buffer;
   int ret;

   /* GL's own FlipY says how the caller addresses the renderbuffer; what this
    * mirror needs is how the DRIVER laid the last image into the target, which
    * is what the readback path reads too.  Hence last_flip_y below, not this. */
   (void)flip_y;
   if (!wvr)
      return false;
   fb = &wvr->softpipe->framebuffer;
   if (op > PIPE_ACCUM_ADD)
      goto invalidate;
   drm_op = (uint32_t)op;

   if (!wvr->cs.accum_supported || wvr->cs.msaa_active ||
       wvr->software_render ||
       wildcat_vbuf_framebuffer_multisampled(wvr) ||
       wildcat_vbuf_map_compute(wvr, &map) != WC_MAP_OK || !map.sub_rect ||
       fb->nr_cbufs != 1 || !fb->cbufs[0].texture)
      goto invalidate;
   cbuf = &fb->cbufs[0];
   if (cbuf->level || cbuf->first_layer || cbuf->last_layer ||
       cbuf->format != cbuf->texture->format ||
       x >= map.fb_width || y >= map.fb_height ||
       width > map.fb_width - x || height > map.fb_height - y ||
       map.y_off >= map.target_height ||
       map.fb_height > map.target_height - map.y_off)
      goto invalidate;

   /* A partial CLEAR/LOAD cannot establish a fresh store: untouched pixels
    * would come from the previous drawable or process. */
   if ((op == PIPE_ACCUM_CLEAR || op == PIPE_ACCUM_LOAD) &&
       !wvr->accum_hw_valid &&
       (x != 0 || y != 0 || width != map.fb_width ||
        height != map.fb_height))
      goto invalidate;
   if (op != PIPE_ACCUM_CLEAR && op != PIPE_ACCUM_LOAD &&
       !wvr->accum_hw_valid)
      goto invalidate;
   /*
    * The engine's float bias path returned the ABSOLUTE value of a negative
    * constant on hardware (glwcaccum section A: a -0.25 clear
    * came back as +0.25).  CLEAR now goes through the sign-exact RHEL3 fill,
    * but ADD's bias and MULT's coefficient still travel that path, so a
    * negative operand stays in the exact software shadow.
    */
   if ((op == PIPE_ACCUM_ADD || op == PIPE_ACCUM_MULT) && value < 0.0f)
      goto invalidate;
   if ((op == PIPE_ACCUM_LOAD || op == PIPE_ACCUM_ACCUM) &&
       (wvr->native_color != cbuf->texture ||
        wvr->software_color == cbuf->texture))
      goto invalidate;

   alpha_buffer = wvr->cs.dest_alpha_supported &&
                  wildcat_vbuf_color_buffer_has_alpha(wvr);
   if (op == PIPE_ACCUM_CLEAR) {
      if (!clear_color)
         goto invalidate;
      for (unsigned i = 0; i < 4; i++)
         clear_rgba[i] = (int32_t)_mesa_lroundevenf(
            CLAMP(clear_color[i], -1.0f, 1.0f) * 32767.0f);
   } else if (op == PIPE_ACCUM_RETURN) {
      /* st_accum validates the render state first, so this is the blend
       * state carrying the GL colour mask core Mesa just applied. */
      const struct pipe_blend_state *blend = wvr->softpipe->blend;
      unsigned mask = blend ? blend->rt[0].colormask : PIPE_MASK_RGBA;

      color_mask = wildcat_vbuf_clear_write_mask(mask, alpha_buffer);
   }

   /*
    * Where GL row y lives in the target.  This is the readback path's own
    * expression (`last_flip_y ? box->y : fb_height - box->y - box->height`)
    * plus the framebuffer's placement: the engine's accumulation copy is
    * mirrored inside the drawable, so a rectangle handed over unmirrored
    * lands on the opposite rows.  Both halves are invisible whenever the
    * rectangle is the whole framebuffer, which is why a full-screen probe
    * could not see either of them -- `clear-accum` in a 400x200 window
    * could.
    */
   hw_y = map.y_off + (wvr->last_flip_y ? y : map.fb_height - y - height);
   ret = wildcat_cs_accum(&wvr->cs, drm_op, value, clear_rgba,
                          color_mask, alpha_buffer, x, hw_y,
                          width, height);
   if (ret)
      goto invalidate;
   if (op == PIPE_ACCUM_CLEAR || op == PIPE_ACCUM_LOAD)
      wvr->accum_hw_valid = true;
   if (op == PIPE_ACCUM_RETURN)
      wildcat_vbuf_mark_native_color(wvr);
   return true;

invalidate:
   if (op == PIPE_ACCUM_RETURN && fb->nr_cbufs && fb->cbufs[0].texture) {
      /* A native colour clear may still be deferred in softpipe.  Resolve it
       * before core Mesa maps the colour renderbuffer for software RETURN;
       * otherwise a later flush paints the old clear over that RETURN. */
      wildcat_vbuf_materialize_shadow_color_res(pipe, wvr,
                                                fb->cbufs[0].texture);
      wvr->fallback_flush(pipe, NULL, 0);
      if (wvr->native_color == fb->cbufs[0].texture)
         wildcat_vbuf_freshen_resource(pipe, wvr,
                                       fb->cbufs[0].texture, 0, 0);
      wildcat_vbuf_mark_software_color(wvr, fb->cbufs[0].texture);
   }
   wildcat_accum_invalidate(wvr);
   return false;
}

/*
 * Does the bound framebuffer have more than one sample per pixel?  Only
 * pipe_resource::nr_samples answers this: pipe_framebuffer_state::samples is
 * set for a no-attachment framebuffer only.
 */
static bool
wildcat_vbuf_framebuffer_multisampled(const struct wildcat_vbuf_render *wvr)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;

   for (unsigned i = 0; i < fb->nr_cbufs; i++)
      if (fb->cbufs[i].texture && fb->cbufs[i].texture->nr_samples > 1)
         return true;
   return fb->zsbuf.texture && fb->zsbuf.texture->nr_samples > 1;
}

static bool
wildcat_vbuf_msaa_control(struct wildcat_vbuf_render *wvr)
{
   const struct pipe_rasterizer_state *raster = wvr->softpipe->rasterizer;
   const struct pipe_blend_state *blend = wvr->softpipe->blend;
   uint32_t control = wvr->cs.msaa_samples == 16 ?
      WC3C_MSAA_MODE_16X_DISABLED :
      (wvr->cs.msaa_samples == 8 ? WC3C_MSAA_MODE_8X_DISABLED :
       WC3C_MSAA_MODE_DISABLED);

   if (!wvr->cs.msaa_active)
      return true;
   if (raster && raster->multisample)
      control |= WC3C_MSAA_ENABLE;
   if (wvr->sample_coverage_enabled) {
      float value = CLAMP(wvr->sample_coverage_value, 0.0f, 1.0f);
      uint32_t coverage = (uint32_t)(value * 255.0f + 0.5f);

      control |= WC3C_MSAA_COVERAGE_ENABLE |
                 (coverage << WC3C_MSAA_COVERAGE_SHIFT);
      if (wvr->sample_coverage_invert)
         control |= WC3C_MSAA_COVERAGE_INVERT;
   }
   if (blend) {
      if (blend->alpha_to_coverage)
         control |= WC3C_MSAA_ALPHA_TO_COVERAGE;
      if (blend->alpha_to_one)
         control |= WC3C_MSAA_ALPHA_TO_ONE;
   }
   return wildcat_cs_set_msaa_control(&wvr->cs, control) == 0;
}

static bool
wildcat_vbuf_fragment_state(struct wildcat_vbuf_render *wvr,
                            struct wc3c_fragment_state *state)
{
   const struct pipe_depth_stencil_alpha_state *dsa =
      wvr->softpipe->depth_stencil;
   const struct pipe_blend_state *blend = wvr->softpipe->blend;
   const struct pipe_rt_blend_state *rt;
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   bool have_depth = wvr->softpipe->framebuffer.zsbuf.texture != NULL;
   bool have_color = fb->nr_cbufs && fb->cbufs[0].texture;
   bool have_alpha = have_color &&
      util_format_has_alpha(fb->cbufs[0].texture->format);
   float alpha_ref;

   wvr->bitmap_alpha_carrier = wvr->bitmap_mask && !have_alpha;
   memset(state, 0, sizeof(*state));
   /*
    * MSCTRL is composed before this function is called.  Alpha-to-coverage
    * consumes source alpha only while multisampling itself is live; alpha-to-
    * one does not.  Carrying this derived predicate in the fragment state
    * makes the existing RGB/RGBA vertex-layout selection do the right thing
    * without inventing a Cougar register word.
    */
   state->sample_alpha_to_coverage =
      wvr->cs.msaa_active &&
      (wvr->cs.msctrl & WC3C_MSAA_ENABLE) &&
      (wvr->cs.msctrl & WC3C_MSAA_ALPHA_TO_COVERAGE);
   /*
    * ABI 1.32: fog only where the modelview went with it.  The kernel requires
    * the pair, and the reason it does is that fog without the matrix is not a
    * lesser fog but a wrong one.  This is the one place that can still see the
    * pair come apart: the geometry path declined the draw after the gate had
    * already armed fog, and the draw module -- which has no eye space -- is
    * about to emit the frame instead.
    *
    * Such a draw comes out UNFOGGED rather than rejected or wrongly fogged, and
    * it is counted: soft_fog_declined must stay at zero, and if a real workload
    * ever moves it, the fix is to divert those draws to softpipe rather than to
    * the draw module.  It stays at zero for every measured workload here,
    * because a program the fog gate recognised has an affine position and an
    * affine colour by construction -- which is what the late declines test.
    */
   /*
    * ABI 1.41: register 50 goes out with every frame, fog or not, so a
    * previous process's 0x88 cannot leak into an unfogged complex-routine
    * draw and a fogged 3D/cube draw always carries the function it needs.
    * Two words; the kernel pins the value against the fog witness.
    */
   state->light_function_emit = 1;
   if (wvr->fog_ok && !wvr->cs.modelview_valid) {
      wildcat_drops.soft_fog_declined++;
   } else if (wvr->fog_ok) {
      state->fog = 1;
      state->fog_mode = wvr->fog_prog.mode;
      state->fog_color = wvr->fog_color;
      state->fog_scale = wvr->fog_scale;
      state->fog_bias = wvr->fog_bias;
      /*
       * The ramp goes out with every fogged frame rather than only on a mode
       * change as the vendor does.  It is 33 words against a state block of
       * hundreds, and it removes a whole class of staleness bug: the register
       * is context state the kernel zeroes at bootstrap, so any missed reload
       * would fog towards a flat zero ramp -- silently, and only after a
       * context reset.  Revisit with a measurement, not a guess.
       */
      state->fog_ramp_reload = 1;
   }
   state->depth_func = PIPE_FUNC_ALWAYS;
   state->alpha_func = PIPE_FUNC_ALWAYS;
   state->blend_func = PIPE_BLEND_ADD;
   state->src_rgb = WC3C_BLEND_ONE;
   state->dst_rgb = WC3C_BLEND_ZERO;
   state->src_alpha = WC3C_BLEND_ONE;
   state->dst_alpha = WC3C_BLEND_ZERO;
   if (wvr->cs.dest_alpha_supported) {
      unsigned mask = blend ? blend->rt[0].colormask : PIPE_MASK_RGBA;

      if (!have_color)
         mask = 0;
      state->destination_alpha = 1;
      state->alpha_buffer = have_alpha;
      state->color_write_mask =
         wildcat_vbuf_fragment_write_mask(mask, have_alpha);
   }

   if (dsa) {
      if (have_depth) {
         state->depth_func = dsa->depth_func;
         state->depth_write = dsa->depth_writemask;
         state->depth_test = dsa->depth_enabled;
      }
      state->alpha_func = dsa->alpha_func;
      state->alpha_test = dsa->alpha_enabled;
      /*
       * ABI 1.34 stencil, ONE FACE.  GL 1.3 has one state tuple and so does the
       * hardware: one control register carrying one comparison, one reference,
       * one value mask and one operation triple.  st/mesa fills stencil[1] only
       * for glStencil*Separate, which is GL 2.0 -- so a genuinely two-sided
       * request is refused rather than silently rendered with the front face's
       * state on both.
       *
       * The write mask is its own register, so a read-only stencil test is
       * expressible: mask 0 leaves the planes untouched.
       */
      if (dsa->stencil[0].enabled && wvr->cs.stencil_supported &&
          have_depth) {
         const struct pipe_stencil_state *st = &dsa->stencil[0];

         if (dsa->stencil[1].enabled)
            return wildcat_vbuf_fragment_unsupported(wvr,
               "two-sided stencil state is not exposed");
         state->stencil = 1;
         state->stencil_func = st->func;
         /* The reference is separate pipe state (set_stencil_ref), and it is
          * the FRONT one -- index 1 exists only for two-sided stencil, which
          * is refused above. */
         state->stencil_ref = wvr->softpipe->stencil_ref.ref_value[0];
         state->stencil_value_mask = st->valuemask;
         state->stencil_write_mask = st->writemask;
         state->stencil_fail = wildcat_vbuf_stencil_op(st->fail_op);
         state->stencil_zfail = wildcat_vbuf_stencil_op(st->zfail_op);
         state->stencil_zpass = wildcat_vbuf_stencil_op(st->zpass_op);
      }
      alpha_ref = dsa->alpha_ref_value;
      if (!(alpha_ref >= 0.0f))
         alpha_ref = 0.0f;
      else if (alpha_ref > 1.0f)
         alpha_ref = 1.0f;
      state->alpha_ref = (uint32_t)(alpha_ref * 255.0f + 0.5f);
   }

   /* st/mesa implements glBitmap as a sampled R8 mask, KILL_IF for a zero
    * sample, and a constant saved raster colour.  The fixed-function Cougar
    * path cannot execute that shader, so the upload stores the mask in alpha
    * and this compare performs exactly its zero-sample discard.  A separate
    * user alpha compare would require composing two predicates; leave that
    * unsupported instead of silently weakening either one. */
   if (wvr->bitmap_mask) {
      if (state->alpha_test && state->alpha_func != PIPE_FUNC_ALWAYS)
         return wildcat_vbuf_fragment_unsupported(wvr,
            "glBitmap combined with a user alpha test is not exposed");
      if (blend && blend->rt[0].blend_enable)
         return wildcat_vbuf_fragment_unsupported(wvr,
            "glBitmap mask discard with blending is not exposed");
      state->alpha_test = 1;
      state->alpha_func = PIPE_FUNC_GREATER;
      state->alpha_ref = 0;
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

   if (wvr->cs.msaa_active) {
      unsigned mask = blend ? blend->rt[0].colormask : PIPE_MASK_RGBA;

      /* Stencil is still excluded.  The RHEL3 MS fragment frame carries no
       * independently validated partial RGB write-mask form. */
      state->stencil = 0;
      if ((mask & PIPE_MASK_RGB) != PIPE_MASK_RGB)
         return wildcat_vbuf_fragment_unsupported(wvr,
            "native MSAA requires full RGB colour writes");
   }

   if (!blend)
      return true;
   /*
    * SAMPLE_ALPHA_TO_COVERAGE and SAMPLE_ALPHA_TO_ONE are multisample fragment
    * operations: GL performs them only when SAMPLE_BUFFERS is one, so on a
    * single-sample framebuffer they are defined no-ops rather than state this
    * backend has to implement.  Refusing them dropped the whole batch, so the
    * draw never landed at all -- which is exactly what
    * `spec@!opengl 1.1@gl-1.3-alpha_to_coverage_nop` asserts against: it checks
    * GL_SAMPLES and GL_SAMPLE_BUFFERS are 0, enables
    * GL_SAMPLE_ALPHA_TO_COVERAGE, and requires all 129 quads of decreasing
    * alpha to draw.  A framebuffer that really is multisampled is still
    * refused.
    */
   if (blend->advanced_blend_func ||
       ((blend->alpha_to_coverage || blend->alpha_to_one) &&
        wildcat_vbuf_framebuffer_multisampled(wvr) &&
        !wvr->cs.msaa_active))
      return wildcat_vbuf_fragment_unsupported(wvr,
         "multisample or advanced blending is not exposed");
   if (blend->independent_blend_enable && blend->max_rt)
      return wildcat_vbuf_fragment_unsupported(wvr,
         "independent multiple-render-target blending is not exposed");

   rt = &blend->rt[0];
   /*
    * ABI 1.34 colour logic operations, placed here so the multisample and
    * independent-blend refusals above still run: those are properties of the
    * blend state that hold whether or not logic op supersedes the equation.
    *
    * GL gives logic op precedence over blending, and the vendor does the same
    * thing structurally -- its blend arm emits no word at all while logic op is
    * on (`if (!bBlendEnabled || bColorLogicOpEnabled) geometry &= 0xf3ffffff`).
    * So this leaves `state->blend` clear rather than composing both, and the
    * client emitter and the kernel both refuse the pair, which is what keeps
    * that agreement checkable instead of assumed.
    */
   if (blend->logicop_enable) {
      if (!wvr->cs.logicop_supported)
         return wildcat_vbuf_fragment_unsupported(wvr,
            "color logic operations need an ABI 1.34 kernel");
      /*
       * The colour write mask is a different register (CG_IMGWRTMASK) and the
       * destination-alpha arm above has already programmed it.  Without that
       * arm there is no mask register at all, and the trick the blend path uses
       * for a masked draw -- ZERO*src + ONE*dst -- is a BLEND, which logic op
       * has just displaced.  So an old kernel plus a partial mask has no
       * expressible answer and must divert.
       */
      if (!state->destination_alpha &&
          (rt->colormask & PIPE_MASK_RGBA) != PIPE_MASK_RGBA)
         return wildcat_vbuf_fragment_unsupported(wvr,
            "a masked colour write with a logic operation needs the ABI 1.20 "
            "write-mask register");
      state->logicop = 1;
      state->logicop_rop = wildcat_vbuf_logicop(blend->logicop_func);
      return true;
   }
   if (!state->destination_alpha && !(rt->colormask & PIPE_MASK_RGBA)) {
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
       * On kernels before ABI 1.20 no colour write-mask register is exposed,
       * so express it on the already-proven blend path instead: ZERO*src +
       * ONE*dst is bit-exact dst for unorm, so the colour buffer is untouched
       * while the depth test and depth write run normally.  The application's
       * own blend state is irrelevant here precisely because no colour is
       * written.
       */
      state->blend = 1;
      state->blend_func = PIPE_BLEND_ADD;
      state->src_rgb = state->src_alpha = WC3C_BLEND_ZERO;
      state->dst_rgb = state->dst_alpha = WC3C_BLEND_ONE;
   } else if (!state->destination_alpha &&
              (rt->colormask & PIPE_MASK_RGB) != PIPE_MASK_RGB) {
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
         bool constant = wvr->cs.blend_constant_supported;

         if (state->blend_func <= PIPE_BLEND_REVERSE_SUBTRACT &&
             (!wildcat_vbuf_blend_factor(rt->rgb_src_factor, false, constant,
                                        &state->src_rgb) ||
              !wildcat_vbuf_blend_factor(rt->rgb_dst_factor, false, constant,
                                        &state->dst_rgb) ||
              !wildcat_vbuf_blend_factor(rt->alpha_src_factor, true, constant,
                                        &state->src_alpha) ||
              !wildcat_vbuf_blend_factor(rt->alpha_dst_factor, true, constant,
                                        &state->dst_alpha)))
            return wildcat_vbuf_fragment_unsupported(wvr,
               constant ? "dual-source blend factors are not exposed" :
                          "constant blend factors need an ABI 1.30 kernel");
         /*
          * The blend colour register is emitted only when a selector reads
          * it, and the emitter decides that from the selectors themselves, so
          * this can be filled unconditionally.  softpipe keeps the value
          * set_blend_color() last received, which is where GL's glBlendColor
          * lands.
          */
         state->blend_color =
            wc3c_pack_blend_color(wvr->softpipe->blend_color.color);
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

/*
 * WILDCAT_MIPMAP: the A/B knob for the mip chain, so the cost of it can be
 * measured against the SAME binary instead of against another build.
 *
 *   1 (default) upload the chain and select the mipmap filter -- what GL asks for
 *   0           no chain at all: the pre-mipmap behaviour, base level only
 *   2           upload the chain but do NOT select a mipmap filter, which
 *               separates the cost of allocating and uploading the levels from
 *               the cost of the hardware sampling them
 *
 * Arm 2 exists because Quake III lost 3.2 fps when mipmapping landed and the
 * upload counter only rose by 29% of a path that is 1% of the frame -- so the
 * two candidate causes had to be separated rather than argued about.
 */
static int
wildcat_mipmap_mode(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_num_option("WILDCAT_MIPMAP", 1);
   return cached;
}

/*
 * Promote a min-filter to its mipmap form and derive the LOD clamp, for the
 * levels that are ACTUALLY resident on this entry.
 *
 * Shared by the residency-hit path and the upload path deliberately.  The chain
 * is per-entry state but the mip filter and LOD range are per-draw sampler
 * state, so a hit has to republish both -- for the same reason the hit path
 * already republishes the allocation geometry.  Getting that wrong is not
 * subtle and it is how this first failed: mipmap-setup does 1 upload and 7
 * hits, only the upload carried the chain, and the other seven draws sampled
 * the base level with a non-mipmap filter.
 *
 * `entry->levels`, never the requested count: the upload truncates the chain
 * when the pool is full, and selecting a mipmap filter for levels that were
 * never allocated is the hazard this driver refused to risk before mipmapping
 * existed at all.
 */
static uint32_t
wildcat_vbuf_mip_filter(const struct wildcat_tex_entry *entry,
                        const struct pipe_sampler_state *samp,
                        uint32_t min_filter, float *min_lod, float *max_lod)
{
   *min_lod = 0.0f;
   *max_lod = 0.0f;
   if (entry->levels <= 1u || !samp)
      return min_filter;
   /* Arm 2: the chain is resident but the sampler is not told to use it. */
   if (wildcat_mipmap_mode() == 2)
      return min_filter;

   min_filter = samp->min_mip_filter == PIPE_TEX_MIPFILTER_LINEAR ?
      (samp->min_img_filter == PIPE_TEX_FILTER_LINEAR ?
       WC3C_TEXFILTER_LINEAR_MIPMAP_LINEAR :
       WC3C_TEXFILTER_NEAREST_MIPMAP_LINEAR) :
      (samp->min_img_filter == PIPE_TEX_FILTER_LINEAR ?
       WC3C_TEXFILTER_LINEAR_MIPMAP_NEAREST :
       WC3C_TEXFILTER_NEAREST_MIPMAP_NEAREST);
   /*
    * GL_TEXTURE_MIN_LOD/MAX_LOD.  Gallium's sampler LODs are relative to the
    * view's first level, which is this entry's level 0, so no base-level term is
    * added here -- unlike __CGValidateTexture, whose configuration word carries
    * the true level-0 extents and therefore must add nBaseLevel.
    *
    * The upper clamp against the resident chain matters: asking for a LOD past
    * the last allocated level would sample an allocation that does not exist.
    */
   *min_lod = samp->min_lod;
   *max_lod = MIN2(samp->max_lod, (float)(entry->levels - 1u));
   if (*min_lod > *max_lod)
      *min_lod = *max_lod;
   return min_filter;
}

/*
 * Level `level`'s extent of a base extent, GL's rule: halve and never go below
 * one.  Used in two places that must agree exactly -- the upload, which
 * allocates each level, and the re-upload of an already resident chain -- so it
 * is written once here rather than inlined twice.
 */
static inline unsigned
wildcat_mip_extent(unsigned base, unsigned level)
{
   unsigned v = base >> level;

   return v ? v : 1u;
}

/*
 * How many mip levels to make resident for this view, 1 meaning "no chain".
 *
 * Every condition here is a restriction this driver can actually honour, not a
 * guess at what the hardware likes:
 *
 * - the sampler has to ASK for mipmapping.  A chain bound under a non-mipmap
 *   min-filter would allocate and upload levels the sampler never reads.
 * - 2D only.  Cube maps spend their address-header slots on the six faces, so a
 *   chain cannot share the header with them (wc3c_validate refuses the pair),
 *   and 3D volumes are one native map with no per-level story yet proven.
 * - the view has to have levels to give.
 * - RGBA mode only: the bitmap-mask path rewrites texels into a coverage mask
 *   for one specific shader, which has no meaning at a minified size.
 * - and the image must be UNPADDED.  A padded NPOT level would need its own
 *   scale and bias per level, because padding 12->16 at level 0 and 6->8 at
 *   level 1 are different fractions of the level; the driver carries one scale
 *   per unit.  This costs nothing in practice: npot_textures is false, so
 *   Mesa never hands us an NPOT mipmapped texture in the first place.
 */
static unsigned
wildcat_vbuf_mip_levels(const struct pipe_sampler_view *view,
                        const struct pipe_sampler_state *samp,
                        uint32_t target, unsigned width, unsigned height,
                        unsigned depth, unsigned pot_w, unsigned pot_h,
                        unsigned pot_d, enum wildcat_tex_mode mode,
                        bool chain_3d)
{
   unsigned levels;

   if (!wildcat_mipmap_mode())
      return 1;
   if (!samp || samp->min_mip_filter == PIPE_TEX_MIPFILTER_NONE)
      return 1;
   if (mode != WILDCAT_TEX_MODE_RGBA)
      return 1;
   /* ABI 1.95: a 3D chain halves the depth too, so it must be unpadded. */
   if (target == WC3C_TEX_TARGET_3D ?
       !chain_3d || view->target != PIPE_TEXTURE_3D || pot_d != depth :
       target != WC3C_TEX_TARGET_2D)
      return 1;
   if (view->target == PIPE_TEXTURE_RECT)
      return 1;
   if (pot_w != width || pot_h != height)
      return 1;
   if (view->u.tex.last_level <= view->u.tex.first_level)
      return 1;
   levels = view->u.tex.last_level - view->u.tex.first_level + 1u;
   return MIN2(levels, WC3C_TEX_MAX_LEVELS);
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

static inline bool
wildcat_vbuf_tex_matches(const struct wildcat_tex_entry *e,
                         const struct pipe_sampler_view *view,
                         unsigned mirror_axes, enum wildcat_tex_mode mode,
                         uint32_t src_gem, const unsigned swizzle[4])
{
   /* An engine-copied entry is identified by the shared object it was
    * filled from; see wildcat_tex_entry::src_gem. */
   return (src_gem ? e->src_gem == src_gem : e->res == view->texture) &&
          e->view_target == view->target &&
          e->view_format == view->format &&
          e->first_level == view->u.tex.first_level &&
          e->last_level == view->u.tex.last_level &&
          e->first_layer == view->u.tex.first_layer &&
          e->last_layer == view->u.tex.last_layer &&
          e->mirror_axes == mirror_axes &&
          e->mode == mode &&
          !memcmp(e->swizzle, swizzle, 4 * sizeof(swizzle[0]));
}

/*
 * The resident entry for `view`, or (view NULL) a free slot.
 *
 * Every texture sync asks, so this ran a linear scan of up to 1024 slots per
 * draw and unit: 2.4-3% of a Quake III frame (perf, 2026-10-04), whose ~380
 * resident textures put a typical hit hundreds of slots deep.  The hint
 * table answers the steady state with one comparison.
 */
static struct wildcat_tex_entry *
wildcat_vbuf_tex_find(struct wildcat_vbuf_render *wvr,
                      const struct pipe_sampler_view *view,
                      unsigned mirror_axes, enum wildcat_tex_mode mode,
                      uint32_t src_gem)
{
   const unsigned slots = wildcat_tex_slots();
   unsigned swizzle[4], h, i;
   uintptr_t key;

   if (!view) {
      for (i = 0; i < slots; i++)
         if (!wvr->tex_cache[i].res)
            return &wvr->tex_cache[i];
      return NULL;
   }
   swizzle[0] = view->swizzle_r;
   swizzle[1] = view->swizzle_g;
   swizzle[2] = view->swizzle_b;
   swizzle[3] = view->swizzle_a;
   key = src_gem ? (uintptr_t)src_gem : (uintptr_t)view->texture;
   h = (unsigned)((key >> 4) ^ (key >> 12) ^ (key >> 20)) &
       (ARRAY_SIZE(wvr->tex_hint) - 1u);
   i = wvr->tex_hint[h];
   if (i < slots &&
       wildcat_vbuf_tex_matches(&wvr->tex_cache[i], view, mirror_axes, mode,
                                src_gem, swizzle))
      return &wvr->tex_cache[i];
   for (i = 0; i < slots; i++) {
      if (wildcat_vbuf_tex_matches(&wvr->tex_cache[i], view, mirror_axes,
                                   mode, src_gem, swizzle)) {
         wvr->tex_hint[h] = (uint16_t)i;
         return &wvr->tex_cache[i];
      }
   }
   return NULL;
}

/* Was `e` filled from this very import of a shared buffer during the frame
 * still being drawn?  See wildcat_tex_entry::shared_frame. */
static bool
wildcat_vbuf_tex_shared_current(const struct wildcat_vbuf_render *wvr,
                                const struct wildcat_tex_entry *e,
                                const struct pipe_sampler_view *view,
                                unsigned generation)
{
   return e && e->shared_frame == wvr->frame_serial &&
          e->res == view->texture && e->generation == generation;
}

/*
 * ABI 1.97: bring softpipe's copy of a texture the engine copied into back in
 * line, before anything on the CPU reads or writes it or the allocation goes
 * away.  The entry is RGBA8 holding the resource's own bytes
 * (wildcat_engine_copy_blit requires it), so the readback's rows are the
 * resource's rows.  Written through softpipe's own map, so the write is not
 * noted as an update to upload: the hardware already holds it.
 */
static bool
wildcat_vbuf_tex_settle(struct wildcat_vbuf_render *wvr,
                        struct wildcat_tex_entry *e)
{
   struct pipe_context *pipe = &wvr->softpipe->pipe;
   struct pipe_transfer *xfer = NULL;
   const unsigned w = e->ew_x1 - e->ew_x0, h = e->ew_y1 - e->ew_y0;
   struct pipe_box box;
   uint8_t *texels, *dst;

   if (!e->engine_written)
      return true;
   texels = malloc((size_t)e->width * e->height * 4u);
   if (!texels ||
       wildcat_cs_tex_readback(&wvr->cs, e->address[0], e->width, e->height,
                               DRM_WILDCAT_TEX_FORMAT_RGBA8, texels)) {
      wildcat_drops.engine_copy_settle_failed++;
      free(texels);
      return false;
   }
   u_box_2d(e->ew_x0, e->ew_y0, w, h, &box);
   dst = wvr->fallback_texture_map(pipe, e->res, 0, PIPE_MAP_WRITE, &box,
                                   &xfer);
   if (!dst) {
      wildcat_drops.engine_copy_settle_failed++;
      free(texels);
      return false;
   }
   for (unsigned y = 0; y < h; y++)
      memcpy(dst + (size_t)y * xfer->stride,
             texels + (((size_t)e->ew_y0 + y) * e->width + e->ew_x0) * 4u,
             (size_t)w * 4u);
   pipe->texture_unmap(pipe, xfer);
   free(texels);
   e->generation = softpipe_resource(e->res)->timestamp;
   e->dirty_generation = 0;
   e->engine_written = false;
   wildcat_drops.engine_copy_settles++;
   return true;
}

static bool
wildcat_vbuf_tex_settle_resource(struct wildcat_vbuf_render *wvr,
                                 const struct pipe_resource *res)
{
   for (unsigned i = 0; i < wildcat_tex_slots(); i++)
      if (wvr->tex_cache[i].res == res && wvr->tex_cache[i].engine_written)
         if (!wildcat_vbuf_tex_settle(wvr, &wvr->tex_cache[i]))
            return false;
   return true;
}

static void
wildcat_vbuf_tex_drop(struct wildcat_vbuf_render *wvr,
                      struct wildcat_tex_entry *e)
{
   const uint32_t allocation_target = e->target == WC3C_TEX_TARGET_3D ?
      WC3C_TEX_TARGET_3D : WC3C_TEX_TARGET_2D;

   /* The only copy of what the engine wrote is about to go. */
   if (e->res)
      wildcat_vbuf_tex_settle(wvr, e);
   for (unsigned i = 0; i < e->map_count; i++)
      wildcat_cs_tex_free(&wvr->cs, allocation_target, e->address[i],
                          e->width, e->height,
                          allocation_target == WC3C_TEX_TARGET_3D ?
                             e->depth : 1, e->format);
   /* Levels 1..N are separate allocations, so they leak unless freed here --
    * and an eviction that leaks is worse than one that fails, because the pool
    * shrinks silently until nothing can be made resident at all. */
   for (unsigned i = 1; i < e->levels; i++)
      if (e->level_address[i])
         wildcat_cs_tex_free(&wvr->cs, allocation_target,
                             e->level_address[i],
                             wildcat_mip_extent(e->width, i),
                             wildcat_mip_extent(e->height, i),
                             allocation_target == WC3C_TEX_TARGET_3D ?
                                wildcat_mip_extent(e->depth, i) : 1u,
                             e->format);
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

/* The residency cache owns a resource reference, so deleting or resizing a
 * GL texture cannot destroy its native allocation by itself. A long-lived
 * compositor otherwise retains dead textures until its own next ENOSPC,
 * starving other DRM files, which can evict only their own allocations.
 * Called after flush has submitted the draws that could still sample it.
 * A count of one proves that this entry is the sole remaining owner. Keep
 * multiply referenced resources conservatively (including alternate views).
 */
static void
wildcat_vbuf_tex_reap_unused(struct wildcat_vbuf_render *wvr)
{
   static int enabled = -1;

   if (enabled < 0)
      enabled = debug_get_bool_option("WILDCAT_TEX_REAP_UNUSED", true);
   if (!enabled)
      return;
   for (unsigned i = 0; i < wildcat_tex_slots(); i++) {
      struct wildcat_tex_entry *e = &wvr->tex_cache[i];

      if (e->res && p_atomic_read(&e->res->reference.count) == 1)
         wildcat_vbuf_tex_drop(wvr, e);
   }
}

static void
wildcat_vbuf_tex_invalidate_resource(struct wildcat_vbuf_render *wvr,
                                     struct pipe_resource *resource)
{
   for (unsigned i = 0; i < WILDCAT_TEX_CACHE_SLOTS; i++)
      if (wvr->tex_cache[i].res == resource)
         wildcat_vbuf_tex_drop(wvr, &wvr->tex_cache[i]);
}

/* ABI 1.99: the vendor's 0x57 generates successive RGBA8 maps in texture
 * memory.  Softpipe's resource remains the authority for diverts and GL
 * readback, so copy each finished level back before reporting success.  A
 * later native draw makes that resource resident in the usual texture cache.
 * The extra transfers are deliberate until that cache can own a mip chain
 * before a sampler view exists at this Gallium callback. */
static bool
wildcat_generate_mipmap(struct pipe_context *pipe,
                        struct pipe_resource *resource,
                        enum pipe_format format, unsigned base_level,
                        unsigned last_level, unsigned first_layer,
                        unsigned last_layer)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);
   uint32_t address[DRM_WILDCAT_MIPMAP_MAX_LEVELS] = {0};
   unsigned allocated = 0, levels, width, height, w, h;
   struct pipe_transfer *xfer = NULL;
   struct pipe_box box;
   uint8_t *texels = NULL, *ptr;
   bool ok = false;

   if (!wvr || !wvr->cs.mipmap_generate_supported ||
       resource->target != PIPE_TEXTURE_2D ||
       resource->format != PIPE_FORMAT_R8G8B8A8_UNORM ||
       format != resource->format || first_layer || last_layer ||
       last_level <= base_level || last_level > resource->last_level)
      return false;
   levels = last_level - base_level + 1;
   width = u_minify(resource->width0, base_level);
   height = u_minify(resource->height0, base_level);
   if (levels > DRM_WILDCAT_MIPMAP_MAX_LEVELS ||
       !width || !height || width > 2048 || height > 2048 ||
       (width & (width - 1)) || (height & (height - 1)) ||
       !wildcat_cs_tex_uploadable(&wvr->cs, WC3C_TEX_TARGET_2D,
                                   width, height, 1))
      return false;
   w = width;
   h = height;
   for (unsigned i = 1; i < levels; i++) {
      if (w == 1 && h == 1)
         return false;
      w = MAX2(1u, w >> 1);
      h = MAX2(1u, h >> 1);
   }
   if (!wildcat_vbuf_tex_settle_resource(wvr, resource))
      return false;
   wildcat_vbuf_tex_invalidate_resource(wvr, resource);
   texels = malloc((size_t)width * height * 4u);
   if (!texels)
      return false;
   u_box_2d(0, 0, width, height, &box);
   ptr = wvr->fallback_texture_map(pipe, resource, base_level,
                                   PIPE_MAP_READ, &box, &xfer);
   if (!ptr)
      goto out;
   for (unsigned y = 0; y < height; y++)
      memcpy(texels + (size_t)y * width * 4u,
             ptr + (size_t)y * xfer->stride, (size_t)width * 4u);
   pipe->texture_unmap(pipe, xfer);
   xfer = NULL;
   w = width;
   h = height;
   for (unsigned i = 0; i < levels; i++) {
      if (wildcat_cs_tex_alloc(&wvr->cs, WC3C_TEX_TARGET_2D,
                               w, h, 1, i, DRM_WILDCAT_TEX_FORMAT_RGBA8,
                               &address[i]))
         goto out;
      allocated++;
      w = MAX2(1u, w >> 1);
      h = MAX2(1u, h >> 1);
   }
   if (wildcat_cs_tex_upload(&wvr->cs, WC3C_TEX_TARGET_2D, address[0],
                             width, height, 1,
                             DRM_WILDCAT_TEX_FORMAT_RGBA8, texels) ||
       wildcat_cs_generate_mipmap(&wvr->cs, width, height, levels, address))
      goto out;
   w = width;
   h = height;
   for (unsigned i = 1; i < levels; i++) {
      w = MAX2(1u, w >> 1);
      h = MAX2(1u, h >> 1);
      if (wildcat_cs_tex_readback(&wvr->cs, address[i], w, h,
                                  DRM_WILDCAT_TEX_FORMAT_RGBA8, texels))
         goto out;
      u_box_2d(0, 0, w, h, &box);
      ptr = wvr->fallback_texture_map(pipe, resource, base_level + i,
                                      PIPE_MAP_WRITE, &box, &xfer);
      if (!ptr)
         goto out;
      for (unsigned y = 0; y < h; y++)
         memcpy(ptr + (size_t)y * xfer->stride,
                texels + (size_t)y * w * 4u, (size_t)w * 4u);
      pipe->texture_unmap(pipe, xfer);
      xfer = NULL;
   }
   ok = true;
out:
   if (xfer)
      pipe->texture_unmap(pipe, xfer);
   for (unsigned i = 0, w = width, h = height; i < allocated; i++) {
      wildcat_cs_tex_free(&wvr->cs, WC3C_TEX_TARGET_2D, address[i], w, h,
                          1, DRM_WILDCAT_TEX_FORMAT_RGBA8);
      w = MAX2(1u, w >> 1);
      h = MAX2(1u, h >> 1);
   }
   free(texels);
   return ok;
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

/*
 * The GEM handle naming a resource, or 0. Only a shared resource has one, and
 * whether it names a render target is the kernel's business: the caller asks for
 * the copy and falls back on ENOENT.
 */
static uint32_t
wildcat_vbuf_resource_gem_handle(struct wildcat_vbuf_render *wvr,
                                 struct pipe_resource *res)
{
   struct pipe_screen *screen = wvr->softpipe->pipe.screen;
   struct winsys_handle whandle;

   /*
    * A winsys displaytarget is the exact condition: only such a resource has a
    * handle at all, and softpipe_resource_get_handle() asserts on one without.
    * PIPE_BIND_SHARED is NOT the test -- an imported EGLImage arrives with bind
    * 0xa (render target | sampler view) and no SHARED bit, so gating on it
    * rejected precisely the resources this path exists for.
    */
   if (!res || !softpipe_resource(res)->dt || !screen->resource_get_handle)
      return 0;

   memset(&whandle, 0, sizeof(whandle));
   whandle.type = WINSYS_HANDLE_TYPE_KMS;
   if (!screen->resource_get_handle(screen, NULL, res, &whandle, 0))
      return 0;
   return whandle.handle;
}

/* The imported buffer's snapshot, granted to this file; see snapshot_seen. */
static bool
wildcat_vbuf_snapshot_lookup(struct wildcat_vbuf_render *wvr,
                             uint32_t gem_handle, uint32_t *address,
                             uint32_t *width, uint32_t *height)
{
   struct wildcat_snapshot_seen *seen = NULL;

   for (unsigned i = 0; i < ARRAY_SIZE(wvr->snapshot_seen); i++)
      if (wvr->snapshot_seen[i].gem_handle == gem_handle &&
          wvr->snapshot_seen[i].frame == wvr->frame_serial)
         seen = &wvr->snapshot_seen[i];
   if (!seen) {
      seen = &wvr->snapshot_seen[wvr->snapshot_seen_next++ %
                                 ARRAY_SIZE(wvr->snapshot_seen)];
      seen->frame = wvr->frame_serial;
      seen->gem_handle = gem_handle;
      seen->ok = !wildcat_cs_snapshot_bind(&wvr->cs, gem_handle,
                                           &seen->address, &seen->width,
                                           &seen->height);
      if (!seen->ok && errno != ENOENT && errno != ENODATA &&
          wildcat_trace_enabled())
         mesa_logw("wildcat: SNAPSHOT/BIND gem %u: %s\n", gem_handle,
                   strerror(errno));
   }
   *address = seen->address;
   *width = seen->width;
   *height = seen->height;
   return seen->ok;
}

/*
 * Put one map's pixels in place, either from a CPU buffer or -- when the source
 * is another process's render target -- with the engine, which never touches
 * system memory. The upload path costs a map, a format conversion and a
 * power-of-two repack per frame; that was 88% of a compositor's CPU.
 */
static bool
wildcat_vbuf_tex_fill(struct wildcat_vbuf_render *wvr, uint32_t allocation_target,
                      uint32_t address, unsigned w, unsigned h, unsigned depth,
                      uint32_t format, const uint8_t *bytes,
                      uint32_t texcopy_src, unsigned copy_w, unsigned copy_h)
{
   if (texcopy_src)
      return wildcat_cs_texcopy(&wvr->cs, texcopy_src, address, w, h,
                                copy_w, copy_h) == 0;
   return wildcat_cs_tex_upload(&wvr->cs, allocation_target, address, w, h,
                                depth, format, bytes) == 0;
}

static struct wildcat_tex_entry *
wildcat_vbuf_tex_upload(struct wildcat_vbuf_render *wvr,
                        const struct pipe_sampler_view *view,
                        unsigned generation, uint32_t target,
                        unsigned pot_w, unsigned pot_h, unsigned pot_d,
                        unsigned map_count, unsigned mirror_axes,
                        enum wildcat_tex_mode mode, uint32_t format,
                        const void *rgba,
                        uint32_t texcopy_src, unsigned copy_w, unsigned copy_h,
                        unsigned levels, const size_t *level_offset,
                        float s_scale, float t_scale, float r_scale,
                        float s_bias, float t_bias, float r_bias)
{
   struct wildcat_tex_entry *e =
      wildcat_vbuf_tex_find(wvr, view, mirror_axes, mode, texcopy_src);
   const uint32_t allocation_target = target == WC3C_TEX_TARGET_3D ?
      WC3C_TEX_TARGET_3D : WC3C_TEX_TARGET_2D;
   const unsigned allocation_depth = allocation_target == WC3C_TEX_TARGET_3D ?
      pot_d : 1;
   /* ABI 1.92: `rgba` holds texels of `format`, already packed. */
   const size_t map_bytes = (size_t)pot_w * pot_h * allocation_depth *
                            wildcat_cs_tex_format_bytes(format);
   const uint8_t *bytes = rgba;
   uint32_t address[6] = {0};
   unsigned allocated = 0;

   /*
    * Refilling in place uses the ENTRY's extents, so a slot whose allocation is
    * not the shape being uploaded must be dropped rather than written into.
    * Matching by pipe_resource made that impossible -- same resource, same
    * size -- but an engine-filled slot is matched by GEM handle, and a handle
    * is per-file and recyclable, so a new buffer of a different size could land
    * on a dead one's number.
    */
   if (e && (e->width != pot_w || e->height != pot_h ||
             e->depth != pot_d || e->map_count != map_count ||
             e->format != format)) {
      wildcat_vbuf_tex_drop(wvr, e);
      e = NULL;
   }

   if (e) {
      /*
       * An engine-filled slot is found by GEM handle, so the resource it holds
       * is the import it was created from, not the one being copied now.
       * Hold the current one: it is what a within-frame reuse compares
       * against, and it stops the slot pinning a long-dead import -- or being
       * reaped as unused while the current import is still sampling it.
       */
      if (texcopy_src && e->res != view->texture)
         pipe_resource_reference(&e->res, view->texture);
      e->shared_frame = 0;
      for (unsigned i = 0; i < e->map_count; i++) {
         if (!wildcat_vbuf_tex_fill(wvr, allocation_target, e->address[i],
                                    e->width, e->height, allocation_depth,
                                    format, bytes + (size_t)i * map_bytes,
                                    texcopy_src, copy_w, copy_h)) {
            const int saved_errno = errno;

            wildcat_vbuf_tex_drop(wvr, e);
            errno = saved_errno;
            return NULL;
         }
         if (format == DRM_WILDCAT_TEX_FORMAT_RGBA8)
            wildcat_vbuf_tex_dump(wildcat_drops.tex_uploads, e->width,
                                  e->height, e->address[i],
                                  bytes + (size_t)i * map_bytes);
      }
      /*
       * A resident chain has to be rewritten level for level, not just at level
       * 0: "same geometry, new texels" is exactly the case a re-specified
       * mipmapped texture hits, and leaving levels 1..N holding the previous
       * image would show the stale one at every minified size.
       */
      for (unsigned i = 1; i < e->levels; i++) {
         if (wildcat_cs_tex_upload(&wvr->cs, allocation_target,
                                   e->level_address[i],
                                   wildcat_mip_extent(e->width, i),
                                   wildcat_mip_extent(e->height, i),
                                   allocation_target == WC3C_TEX_TARGET_3D ?
                                      wildcat_mip_extent(e->depth, i) : 1u,
                                   format, bytes + level_offset[i])) {
            wildcat_vbuf_tex_drop(wvr, e);
            return NULL;
         }
      }
      e->generation = generation;
      e->s_scale = s_scale;
      e->t_scale = t_scale;
      e->r_scale = r_scale;
      e->s_bias = s_bias;
      e->t_bias = t_bias;
      e->r_bias = r_bias;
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
      e = wildcat_vbuf_tex_find(wvr, NULL, 0, WILDCAT_TEX_MODE_RGBA, 0);
      assert(e);
   }

   /* The pool can be full even with slots free; give the allocator room by
    * evicting until every map fits, or until there is nothing left to evict. */
   while (allocated < map_count) {
      if (!wildcat_cs_tex_alloc(&wvr->cs, allocation_target, pot_w, pot_h,
                                allocation_depth, 0u, format,
                                &address[allocated])) {
         allocated++;
         continue;
      }
      if (errno != ENOSPC || !wildcat_vbuf_tex_evict(wvr))
         goto fail;
   }

   for (unsigned i = 0; i < map_count; i++) {
      if (!wildcat_vbuf_tex_fill(wvr, allocation_target, address[i],
                                 pot_w, pot_h, allocation_depth, format,
                                 bytes + (size_t)i * map_bytes,
                                 texcopy_src, copy_w, copy_h))
         goto fail;
      if (!texcopy_src && format == DRM_WILDCAT_TEX_FORMAT_RGBA8)
         wildcat_vbuf_tex_dump(wildcat_drops.tex_uploads, pot_w, pot_h,
                               address[i], bytes + (size_t)i * map_bytes);
   }

   /*
    * Each level is its OWN allocation and its own upload -- that is the vendor's
    * shape too: C3RestoreMap addresses pTexture->map[lod].cougarMap[c].address
    * per level and issues one DMA each, and CGCreateTextureMap takes a
    * WCTextureMapRequest whose `lod` field names the level being allocated.
    * There is no single strided image to place them in.
    *
    * A level that cannot be allocated is not fatal to the texture: fall back to
    * the levels obtained so far and let the header name only those, rather than
    * failing a draw that a shorter chain can still serve correctly.  The chain
    * is contiguous from level 0 by construction, so truncating it is a valid
    * chain.
    */
   for (unsigned i = 1; i < levels; i++) {
      const unsigned lw = wildcat_mip_extent(pot_w, i);
      const unsigned lh = wildcat_mip_extent(pot_h, i);
      /* ABI 1.95: a 3D level halves its depth as well. */
      const unsigned ld = allocation_target == WC3C_TEX_TARGET_3D ?
                          wildcat_mip_extent(pot_d, i) : 1u;
      uint32_t level_addr = 0;

      /* `allocated_level` rather than `level_addr != 0`: address 0 is a real
       * address the pool hands out, so it cannot double as "nothing here". */
      bool allocated_level =
         wildcat_cs_tex_alloc(&wvr->cs, allocation_target, lw, lh, ld,
                              i, format, &level_addr) == 0;

      if (!allocated_level ||
          wildcat_cs_tex_upload(&wvr->cs, allocation_target, level_addr,
                                lw, lh, ld, format,
                                bytes + level_offset[i])) {
         if (allocated_level)
            wildcat_cs_tex_free(&wvr->cs, allocation_target, level_addr,
                                lw, lh, ld, format);
         levels = i;
         break;
      }
      e->level_address[i] = level_addr;
   }
   e->levels = levels;

   pipe_resource_reference(&e->res, view->texture);
   e->src_gem = texcopy_src;
   e->generation = generation;
   memcpy(e->address, address, sizeof(e->address));
   e->target = target;
   e->map_count = map_count;
   e->width = pot_w;
   e->height = pot_h;
   e->depth = pot_d;
   e->view_target = view->target;
   e->view_format = view->format;
   e->first_level = view->u.tex.first_level;
   e->last_level = view->u.tex.last_level;
   e->first_layer = view->u.tex.first_layer;
   e->last_layer = view->u.tex.last_layer;
   e->mirror_axes = mirror_axes;
   e->mode = mode;
   e->format = format;
   e->swizzle[0] = view->swizzle_r;
   e->swizzle[1] = view->swizzle_g;
   e->swizzle[2] = view->swizzle_b;
   e->swizzle[3] = view->swizzle_a;
   e->s_scale = s_scale;
   e->t_scale = t_scale;
   e->r_scale = r_scale;
   e->s_bias = s_bias;
   e->t_bias = t_bias;
   e->r_bias = r_bias;
   e->last_use = ++wvr->tex_clock;
   return e;

fail:
   {
      const int saved_errno = errno;

      while (allocated)
         wildcat_cs_tex_free(&wvr->cs, allocation_target,
                             address[--allocated], pot_w, pot_h,
                             allocation_depth, format);
      errno = saved_errno;
   }
   return NULL;
}

static uint8_t
wildcat_vbuf_swizzle_byte(const uint8_t rgba[4], unsigned swizzle)
{
   switch (swizzle) {
   case PIPE_SWIZZLE_X:
   case PIPE_SWIZZLE_Y:
   case PIPE_SWIZZLE_Z:
   case PIPE_SWIZZLE_W:
      return rgba[swizzle];
   case PIPE_SWIZZLE_1:
      return 255;
   default:
      return 0;
   }
}

static void
wildcat_vbuf_swizzle_pixel(const unsigned swizzle[4], uint8_t *p)
{
   uint8_t rgba[4];

   memcpy(rgba, p, sizeof(rgba));
   for (unsigned i = 0; i < 4; i++)
      p[i] = wildcat_vbuf_swizzle_byte(rgba, swizzle[i]);
}

/*
 * Does the component map leave every texel alone?  PIPE_SWIZZLE_X..W are 0..3,
 * so the identity is swizzle[i] == i, and wildcat_vbuf_swizzle_byte() then
 * returns rgba[i] for each i -- the walk reads four bytes and writes the same
 * four back.  A plain RGB/RGBA texture, which is nearly all of them, is exactly
 * that case.
 */
static bool
wildcat_vbuf_swizzle_is_identity(const unsigned swizzle[4])
{
   return swizzle[0] == PIPE_SWIZZLE_X && swizzle[1] == PIPE_SWIZZLE_Y &&
          swizzle[2] == PIPE_SWIZZLE_Z && swizzle[3] == PIPE_SWIZZLE_W;
}

/*
 * ...or leaves them alone because the format's alpha is already one.  An RGBX
 * format (util_format_has_alpha1) unpacks its alpha as 255, so a view that
 * forces alpha to PIPE_SWIZZLE_1 writes back the byte it read.  That is the
 * B8G8R8X8 window buffer every Wayland client commits: its view is XYZ1, and
 * walking it cost 40% of the compositor's samples for nothing.
 */
static bool
wildcat_vbuf_swizzle_keeps_texels(enum pipe_format format,
                                  const unsigned swizzle[4])
{
   if (wildcat_vbuf_swizzle_is_identity(swizzle))
      return true;
   return swizzle[0] == PIPE_SWIZZLE_X && swizzle[1] == PIPE_SWIZZLE_Y &&
          swizzle[2] == PIPE_SWIZZLE_Z && swizzle[3] == PIPE_SWIZZLE_1 &&
          util_format_has_alpha1(format);
}

/*
 * ABI 1.92: WILDCAT_TEXEL_FORMATS, a mask of the DRM_WILDCAT_TEX_FORMAT_*
 * values a texture may be stored in besides RGBA8 (bit n allows format n).
 * The default allows all seven; 0 is the RGBA8-only reference arm.
 */
static unsigned
wildcat_texel_formats_mask(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = (int)debug_get_num_option("WILDCAT_TEXEL_FORMATS", 0xfe) &
               0xfe;
   return (unsigned)cached;
}

/*
 * What one RGBA component of a view IS: one of the resource's channels
 * (PIPE_SWIZZLE_X..W, after the format's own swizzle) or a constant
 * (PIPE_SWIZZLE_0/1).  `bits` is the channel's width, 0 for a constant;
 * false when the component is anything this path does not store as unorm.
 */
static bool
wildcat_vbuf_texel_component(const struct util_format_description *desc,
                             unsigned view_swizzle, unsigned *what,
                             unsigned *bits)
{
   unsigned s = view_swizzle;

   if (s <= PIPE_SWIZZLE_W)
      s = desc->swizzle[s];
   *what = s;
   *bits = 0;
   if (s == PIPE_SWIZZLE_0 || s == PIPE_SWIZZLE_1)
      return true;
   if (s > PIPE_SWIZZLE_W)
      return false;
   if (desc->channel[s].type != UTIL_FORMAT_TYPE_UNSIGNED ||
       !desc->channel[s].normalized || desc->channel[s].pure_integer)
      return false;
   *bits = desc->channel[s].size;
   return true;
}

/*
 * ABI 1.92: the narrowest native texel format a view's texels can be stored in
 * WITHOUT changing one sampled value, or RGBA8.
 *
 * The texels reach the upload decoded to RGBA8 and through the view's swizzle,
 * so what decides is what each of the four components is: one of the
 * resource's channels, or a constant.  tests/wc3dtex `formats` measured how
 * every class comes back as RGBA (2026-10-20): L8 as (L, L, L, 255), A8 as
 * (0, 0, 0, A), LA8 as (L, L, L, A), I8 as (I, I, I, I), RGB8 as
 * (R, G, B, 255); RGBA4 by nibble replication (x * 17) and RGB5_A1 by bit
 * replication ((x << 3) | (x >> 2)), which is exactly how Mesa's own 8-bit
 * unpack widens a 4- or 5-bit channel (EXTEND_NORMALIZED_INT).  So a class is
 * chosen only when its expansion gives back the very RGBA8 this path would
 * have uploaded: the 8-bit classes for 8-bit channels and constants, the 4-
 * and 5-bit classes only for channels that were that wide to begin with.
 *
 * A bitmap mask is rewritten texel by texel and an engine-filled or
 * snapshot texture is RGBA8 by construction; both stay RGBA8, as does a
 * compressed or sRGB view, whose RGBA8 is a decode rather than a copy.
 */
static uint32_t
wildcat_vbuf_texel_format(const struct wildcat_vbuf_render *wvr,
                          const struct pipe_sampler_view *view,
                          enum wildcat_tex_mode mode)
{
   const struct util_format_description *desc =
      util_format_description(view->format);
   const unsigned view_swizzle[4] = {
      view->swizzle_r, view->swizzle_g, view->swizzle_b, view->swizzle_a,
   };
   const unsigned allowed = wildcat_texel_formats_mask();
   unsigned what[4], bits[4];
   bool rgb_same, rgb_zero, rgb_bits8 = true, all_bits4 = true;
   bool rgb_bits5 = true;

   if (!wvr->cs.texel_formats_supported || !allowed ||
       mode != WILDCAT_TEX_MODE_RGBA || !desc ||
       desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB)
      return DRM_WILDCAT_TEX_FORMAT_RGBA8;
   for (unsigned i = 0; i < 4; i++) {
      if (!wildcat_vbuf_texel_component(desc, view_swizzle[i], &what[i],
                                        &bits[i]))
         return DRM_WILDCAT_TEX_FORMAT_RGBA8;
      if (bits[i] && bits[i] != 4)
         all_bits4 = false;
      if (i < 3 && bits[i] && bits[i] != 8)
         rgb_bits8 = false;
      if (i < 3 && bits[i] && bits[i] != 5)
         rgb_bits5 = false;
   }
   rgb_same = what[0] == what[1] && what[1] == what[2];
   rgb_zero = rgb_same && what[0] == PIPE_SWIZZLE_0;
#define WC_ALLOWED(f) (allowed & (1u << DRM_WILDCAT_TEX_FORMAT_##f))
   if (rgb_zero && (bits[3] == 8 || !bits[3]) && WC_ALLOWED(A8))
      return DRM_WILDCAT_TEX_FORMAT_A8;
   if (rgb_same && rgb_bits8) {
      if (what[3] == PIPE_SWIZZLE_1 && WC_ALLOWED(L8))
         return DRM_WILDCAT_TEX_FORMAT_L8;
      if (what[3] == what[0] && WC_ALLOWED(I8))
         return DRM_WILDCAT_TEX_FORMAT_I8;
      if ((bits[3] == 8 || !bits[3]) && WC_ALLOWED(LA8))
         return DRM_WILDCAT_TEX_FORMAT_LA8;
   }
   if (all_bits4 && WC_ALLOWED(RGBA4))
      return DRM_WILDCAT_TEX_FORMAT_RGBA4;
   if (rgb_bits5 && (bits[3] == 1 || !bits[3]) && WC_ALLOWED(RGB5_A1) &&
       (bits[0] || bits[1] || bits[2]))
      return DRM_WILDCAT_TEX_FORMAT_RGB5_A1;
   if (rgb_bits8 && what[3] == PIPE_SWIZZLE_1 && WC_ALLOWED(RGB8))
      return DRM_WILDCAT_TEX_FORMAT_RGB8;
#undef WC_ALLOWED
   return DRM_WILDCAT_TEX_FORMAT_RGBA8;
}

/*
 * Pack `texels` RGBA8 texels from `src` into native format `format` at `dst`
 * (the host layouts of struct drm_wildcat_texture: the 16-bit classes are
 * little-endian words with R in the low bits).  `dst` may be `src`: each output
 * texel is no wider than its input and lands at or before it, so the walk
 * forward never overwrites a texel it has yet to read.  Returns the bytes
 * written.
 */
static size_t
wildcat_vbuf_pack_texels(uint8_t *dst, const uint8_t *src, size_t texels,
                         uint32_t format)
{
   const uint8_t *s = src;
   uint8_t *d = dst;
   uint8_t *const p = dst;

   if (format == DRM_WILDCAT_TEX_FORMAT_RGBA8) {
      memmove(dst, src, texels * 4u);
      return texels * 4u;
   }

   switch (format) {
   case DRM_WILDCAT_TEX_FORMAT_RGB8:
      for (size_t i = 0; i < texels; i++, s += 4, d += 3) {
         const uint8_t r = s[0], g = s[1], b = s[2];

         d[0] = r;
         d[1] = g;
         d[2] = b;
      }
      break;
   case DRM_WILDCAT_TEX_FORMAT_LA8:
      for (size_t i = 0; i < texels; i++, s += 4, d += 2) {
         const uint8_t l = s[0], a = s[3];

         d[0] = l;
         d[1] = a;
      }
      break;
   case DRM_WILDCAT_TEX_FORMAT_A8:
      for (size_t i = 0; i < texels; i++, s += 4)
         *d++ = s[3];
      break;
   case DRM_WILDCAT_TEX_FORMAT_L8:
   case DRM_WILDCAT_TEX_FORMAT_I8:
      for (size_t i = 0; i < texels; i++, s += 4)
         *d++ = s[0];
      break;
   case DRM_WILDCAT_TEX_FORMAT_RGBA4:
      for (size_t i = 0; i < texels; i++, s += 4, d += 2) {
         const unsigned v = (s[0] >> 4) | (s[1] >> 4) << 4 |
                            (s[2] >> 4) << 8 | (s[3] >> 4) << 12;

         d[0] = (uint8_t)v;
         d[1] = (uint8_t)(v >> 8);
      }
      break;
   case DRM_WILDCAT_TEX_FORMAT_RGB5_A1:
      for (size_t i = 0; i < texels; i++, s += 4, d += 2) {
         const unsigned v = (s[0] >> 3) | (s[1] >> 3) << 5 |
                            (s[2] >> 3) << 10 | (s[3] >> 7) << 15;

         d[0] = (uint8_t)v;
         d[1] = (uint8_t)(v >> 8);
      }
      break;
   default:
      return 0;
   }
   return (size_t)(d - p);
}

/*
 * The byte gather for storing an 8-bit unorm ARRAY resource in `format`: for
 * each byte of a stored texel, the source byte it is, or WC_GATHER_ZERO /
 * WC_GATHER_ONE for a constant.  An array format keeps channel i at byte i on
 * either endian (u_format_parse.py copies the little-endian channel list for
 * is_array formats), so the view's components, followed through the format's
 * own swizzle, name source bytes directly.  The state tracker's views carry
 * the base format's swizzle -- L8 as XXX1, A8 as 000W, LA8 as XXXW, RGBX as
 * XYZ1 -- so the gather, not the swizzle, is what has to be the identity for
 * the resource's bytes to BE the upload's.  false for any other resource.
 */
#define WC_GATHER_ZERO 0xfeu
#define WC_GATHER_ONE  0xffu

static bool
wildcat_vbuf_texel_gather(const struct pipe_sampler_view *view,
                          uint32_t format, uint8_t gather[4],
                          unsigned *src_bytes, bool *identity)
{
   const struct util_format_description *desc =
      util_format_description(view->format);
   const unsigned view_swizzle[4] = {
      view->swizzle_r, view->swizzle_g, view->swizzle_b, view->swizzle_a,
   };
   /* Which RGBA component each stored byte of the format holds. */
   static const uint8_t stored[8][4] = {
      [DRM_WILDCAT_TEX_FORMAT_RGBA8] = { 0, 1, 2, 3 },
      [DRM_WILDCAT_TEX_FORMAT_RGB8] = { 0, 1, 2 },
      [DRM_WILDCAT_TEX_FORMAT_LA8] = { 0, 3 },
      [DRM_WILDCAT_TEX_FORMAT_A8] = { 3 },
      [DRM_WILDCAT_TEX_FORMAT_L8] = { 0 },
      [DRM_WILDCAT_TEX_FORMAT_I8] = { 0 },
   };
   const unsigned n = wildcat_cs_tex_format_bytes(format);

   if (!desc || !desc->is_array || desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->block.width != 1 || desc->block.height != 1 ||
       desc->block.bits != 8u * desc->nr_channels || !n ||
       format == DRM_WILDCAT_TEX_FORMAT_RGBA4 ||
       format == DRM_WILDCAT_TEX_FORMAT_RGB5_A1)
      return false;
   *identity = n == desc->nr_channels;
   for (unsigned j = 0; j < n; j++) {
      unsigned what, bits;

      if (!wildcat_vbuf_texel_component(desc, view_swizzle[stored[format][j]],
                                        &what, &bits))
         return false;
      if (what == PIPE_SWIZZLE_0)
         gather[j] = WC_GATHER_ZERO;
      else if (what == PIPE_SWIZZLE_1)
         gather[j] = WC_GATHER_ONE;
      else if (bits == 8)
         gather[j] = (uint8_t)what;
      else
         return false;
      *identity = *identity && gather[j] == j;
   }
   *src_bytes = desc->nr_channels;
   return true;
}

/* Mirror and edge-pad a plane whose logical image (`width` x `height`, at
 * `normal_x`/`normal_y` texels in when an axis is mirrored) is already in
 * place, `bpt` bytes a texel -- the same reflect-then-replicate the RGBA8
 * path does inline. */
static void
wildcat_vbuf_mirror_pad_plane(uint8_t *dst, unsigned bpt, unsigned width,
                              unsigned height, unsigned pot_w, unsigned pot_h,
                              bool mirror_s, bool mirror_t)
{
   const size_t stride = (size_t)pot_w * bpt;
   const unsigned normal_x = mirror_s ? width : 0;
   const unsigned normal_y = mirror_t ? height : 0;
   const unsigned logical_w = width + normal_x;
   const unsigned logical_h = height + normal_y;

   for (unsigned y = 0; y < height; y++) {
      uint8_t *row = dst + (size_t)(normal_y + y) * stride;

      if (mirror_s)
         for (unsigned x = 0; x < width; x++)
            memcpy(&row[x * bpt], &row[(normal_x + width - 1u - x) * bpt],
                   bpt);
      for (unsigned x = logical_w; x < pot_w; x++)
         memcpy(&row[x * bpt], &row[(logical_w - 1u) * bpt], bpt);
   }
   if (mirror_t)
      for (unsigned y = 0; y < height; y++)
         memcpy(dst + (size_t)y * stride,
                dst + (size_t)(normal_y + height - 1u - y) * stride, stride);
   for (unsigned y = logical_h; y < pot_h; y++)
      memcpy(dst + (size_t)y * stride,
             dst + (size_t)(logical_h - 1u) * stride, stride);
}

/* Decode one source slice through the sampler view, optionally reverse its
 * rows, prepend a reflected copy on S/T, then edge-pad it to POT.  Row reversal
 * normalizes a staged render-target snapshot to the bottom-up order produced
 * by engine TEXCOPY, so the compositor sees the same texture orientation when
 * a live target has already begun its next frame and TEXCOPY returns EBUSY.
 * The reflected+normal image turns mirror wrap into an affine coordinate map
 * that the Cougar's ordinary REPEAT/CLAMP modes can sample exactly. */
static bool
wildcat_vbuf_unpack_plane(const struct pipe_sampler_view *view,
                          const uint8_t *src, unsigned src_stride,
                          unsigned width, unsigned height,
                          unsigned pot_w, unsigned pot_h,
                          bool mirror_s, bool mirror_t, bool flip_y,
                          enum wildcat_tex_mode mode, uint8_t *dst)
{
   const struct util_format_unpack_description *unpack =
      util_format_unpack_description(view->format);
   const unsigned swizzle[4] = {
      view->swizzle_r, view->swizzle_g, view->swizzle_b, view->swizzle_a,
   };
   /*
    * SKIP THE TEXEL WALK WHEN IT CANNOT CHANGE ANYTHING.  The swizzle is a
    * property of the view, not of a texel, so hoist it -- it used to be rebuilt
    * from the view for every pixel -- and when it is the identity and we are not
    * building a bitmap mask, do not walk the texels at all.
    *
    * This was 20% of the whole process in perf, doing nothing: one 1024x1024
    * upload is 1048576 calls, and piglit streaming-texture-leak does 5000 of
    * them.  Its texture path was 693.6 s of 718.8 s wall against 107.4 s of
    * ioctl, i.e. the upload was CPU-bound on work with no effect.
    */
   /*
    * Mesa's LATC 8unorm unpack is the raw RGTC delegation -- (L, A, 0, 255)
    * for LATC2 and (L, 0, 0, 255) for LATC1 -- while its FLOAT unpack (what
    * softpipe samples, u_format_latc.c) expands to the described
    * (L, L, L, A).  The sampler view's swizzle is built for the described
    * form, so decoding through the 8unorm path alone loses the alpha plane:
    * GL_COMPRESSED_LUMINANCE_ALPHA read A=255 everywhere
    * (fbo-generatemipmap-formats' one failing format, C2 of the GL 1.3
    * closure).  Repair the channels to the described semantics before the
    * swizzle.  RGTC1/RGTC2 proper are honest R/RG formats and stay raw.
    */
   const bool latc_repair = view->format == PIPE_FORMAT_LATC1_UNORM ||
                            view->format == PIPE_FORMAT_LATC2_UNORM;
   const bool walk_texels = mode == WILDCAT_TEX_MODE_BITMAP_MASK ||
                            latc_repair ||
                            !wildcat_vbuf_swizzle_keeps_texels(view->format,
                                                               swizzle);
   const unsigned dst_stride = pot_w * 4u;
   const unsigned normal_x = mirror_s ? width : 0;
   const unsigned normal_y = mirror_t ? height : 0;
   const unsigned logical_w = width + normal_x;
   const unsigned logical_h = height + normal_y;
   unsigned mask_set = 0;

   if (!unpack || (!unpack->unpack_rgba_8unorm &&
                   !unpack->unpack_rgba_8unorm_rect))
      return false;

   /*
    * R8G8B8A8_UNORM IS ALREADY THE LAYOUT WE WANT, so copy the rows instead of
    * "unpacking" them.  util_format_unpack_rgba_8unorm_rect() dispatches to the
    * format's generic per-texel unpack, and for this format that is a four-byte
    * move per pixel dressed up as a conversion: perf put
    * util_format_r8g8b8a8_unorm_unpack_rgba_8unorm at 20.9% of the whole process
    * during piglit streaming-texture-leak.  B8G8R8X8 is another common hot
    * path: it is the Wayland/XRGB8888 layout used for window buffers, and only
    * needs its red and blue bytes exchanged plus an opaque alpha.  All other
    * formats still use the general conversion path.
    */
   if (view->format == PIPE_FORMAT_R8G8B8A8_UNORM) {
      uint8_t *d = dst + (size_t)normal_y * dst_stride + normal_x * 4u;

      for (unsigned y = 0; y < height; y++)
         memcpy(d + (size_t)y * dst_stride,
                src + (size_t)(flip_y ? height - 1u - y : y) * src_stride,
                (size_t)width * 4u);
   } else if (view->format == PIPE_FORMAT_B8G8R8X8_UNORM) {
      uint8_t *d = dst + (size_t)normal_y * dst_stride + normal_x * 4u;

      for (unsigned y = 0; y < height; y++) {
         const uint8_t *s =
            src + (size_t)(flip_y ? height - 1u - y : y) * src_stride;
         uint8_t *row = d + (size_t)y * dst_stride;

         /*
          * One word per texel rather than seven byte accesses: this loop is
          * the compositor's whole cost for a window whose engine copy was
          * declined.  sparc64 traps a misaligned word access, so an unaligned
          * row keeps the byte loop.
          */
         if (!(((uintptr_t)s | (uintptr_t)row) & 3u)) {
            const uint32_t *s32 = (const uint32_t *)s;
            uint32_t *d32 = (uint32_t *)row;

            for (unsigned x = 0; x < width; x++) {
               const uint32_t v = s32[x];

#if UTIL_ARCH_BIG_ENDIAN
               /* B,G,R,X in memory is 0xBBGGRRXX; R,G,B,255 is 0xRRGGBBff. */
               d32[x] = ((v << 16) & 0xff000000u) | (v & 0x00ff0000u) |
                        ((v >> 16) & 0x0000ff00u) | 0x000000ffu;
#else
               /* B,G,R,X in memory is 0xXXRRGGBB; R,G,B,255 is 0xffBBGGRR. */
               d32[x] = ((v >> 16) & 0x000000ffu) | (v & 0x0000ff00u) |
                        ((v << 16) & 0x00ff0000u) | 0xff000000u;
#endif
            }
            continue;
         }
         for (unsigned x = 0; x < width; x++) {
            row[x * 4u + 0] = s[x * 4u + 2];
            row[x * 4u + 1] = s[x * 4u + 1];
            row[x * 4u + 2] = s[x * 4u + 0];
            row[x * 4u + 3] = 255u;
         }
      }
   } else if (flip_y) {
      uint8_t *d = dst + (size_t)normal_y * dst_stride + normal_x * 4u;

      for (unsigned y = 0; y < height; y++)
         util_format_unpack_rgba_8unorm_rect(
            view->format, d + (size_t)y * dst_stride, dst_stride,
            src + (size_t)(height - 1u - y) * src_stride, src_stride,
            width, 1u);
   } else {
      util_format_unpack_rgba_8unorm_rect(
         view->format,
         dst + (size_t)normal_y * dst_stride + normal_x * 4u, dst_stride,
         src, src_stride, width, height);
   }
   for (unsigned y = 0; y < height; y++) {
      uint8_t *row = dst + (size_t)(normal_y + y) * dst_stride;

      if (walk_texels)
         for (unsigned x = 0; x < width; x++) {
            uint8_t *p = &row[(normal_x + x) * 4u];

            if (latc_repair) {
               p[3] = view->format == PIPE_FORMAT_LATC2_UNORM ? p[1] : 255u;
               p[1] = p[2] = p[0];
            }
            wildcat_vbuf_swizzle_pixel(swizzle, p);
            if (mode == WILDCAT_TEX_MODE_BITMAP_MASK) {
               /* st stores the transparent background as 0xff.  The matched
                * shader computes sample.x != 0 and KILL_IFs its negation, so a
                * zero sample is the set bitmap bit that survives. */
               const uint8_t mask = p[0] ? 0 : 255;

               p[0] = p[1] = p[2] = 255;
               p[3] = mask;
               mask_set += mask != 0;
            }
         }
      if (mirror_s)
         for (unsigned x = 0; x < width; x++)
            memcpy(&row[x * 4u],
                   &row[(normal_x + width - 1u - x) * 4u], 4u);
      /* The pad is as wide as 60% of a 640-wide window, so fill it a word at
       * a time rather than with a four-byte memcpy per texel.  Rows are
       * word-aligned (a malloc'd base, strides and offsets in whole texels);
       * the check only keeps a misaligned store from trapping on sparc64. */
      if (logical_w < pot_w && !((uintptr_t)row & 3u)) {
         uint32_t edge;

         memcpy(&edge, &row[(logical_w - 1u) * 4u], 4u);
         util_memset32(&row[logical_w * 4u], edge, pot_w - logical_w);
      } else {
         for (unsigned x = logical_w; x < pot_w; x++)
            memcpy(&row[x * 4u], &row[(logical_w - 1u) * 4u], 4u);
      }
   }
   if (mirror_t)
      for (unsigned y = 0; y < height; y++)
         memcpy(dst + (size_t)y * dst_stride,
                dst + (size_t)(normal_y + height - 1u - y) * dst_stride,
                dst_stride);
   for (unsigned y = logical_h; y < pot_h; y++)
      memcpy(dst + (size_t)y * dst_stride,
             dst + (size_t)(logical_h - 1u) * dst_stride, dst_stride);
   if (mode == WILDCAT_TEX_MODE_BITMAP_MASK && wildcat_trace_enabled())
      mesa_logw("wildcat: bitmap mask %u/%u source texels set\n",
                mask_set, width * height);
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: unpack %s %ux%u swizzle %u%u%u%u first texel "
                "%02x %02x %02x %02x\n",
                util_format_name(view->format), width, height,
                swizzle[0], swizzle[1], swizzle[2], swizzle[3],
                dst[normal_y * dst_stride + normal_x * 4u],
                dst[normal_y * dst_stride + normal_x * 4u + 1u],
                dst[normal_y * dst_stride + normal_x * 4u + 2u],
                dst[normal_y * dst_stride + normal_x * 4u + 3u]);
   return true;
}

/*
 * ABI 1.92: wildcat_vbuf_unpack_plane, but writing native format `format`
 * (wildcat_vbuf_texel_format's choice for this view) at `dst`, pot_w * pot_h
 * texels of its own width.  RGBA8 is wildcat_vbuf_unpack_plane unchanged.
 *
 * An 8-bit array resource is gathered byte by byte straight into the format
 * (wildcat_vbuf_texel_gather) -- a plain row copy when its bytes already are
 * the format's, as an L8, A8, I8 or L8A8 texture's are -- because Mesa's
 * generic 8unorm unpack plus the view's swizzle cost 80-100 ns a texel there
 * (glwctexfmt bench, 2026-10-20).  Anything else goes the RGBA8 way and is
 * packed after.
 */
static bool
wildcat_vbuf_unpack_plane_format(const struct pipe_sampler_view *view,
                                 const uint8_t *src, unsigned src_stride,
                                 unsigned width, unsigned height,
                                 unsigned pot_w, unsigned pot_h,
                                 bool mirror_s, bool mirror_t, bool flip_y,
                                 enum wildcat_tex_mode mode, uint32_t format,
                                 uint8_t *dst)
{
   const unsigned bpt = wildcat_cs_tex_format_bytes(format);
   const size_t dst_stride = (size_t)pot_w * bpt;
   const unsigned normal_x = mirror_s ? width : 0;
   const unsigned normal_y = mirror_t ? height : 0;
   uint8_t gather[4];
   unsigned src_bytes;
   bool identity;

   if (format == DRM_WILDCAT_TEX_FORMAT_RGBA8)
      return wildcat_vbuf_unpack_plane(view, src, src_stride, width, height,
                                       pot_w, pot_h, mirror_s, mirror_t,
                                       flip_y, mode, dst);
   if (!bpt || mode != WILDCAT_TEX_MODE_RGBA)
      return false;
   if (wildcat_vbuf_texel_gather(view, format, gather, &src_bytes,
                                 &identity)) {
      for (unsigned y = 0; y < height; y++) {
         const uint8_t *s =
            src + (size_t)(flip_y ? height - 1u - y : y) * src_stride;
         uint8_t *d = dst + (size_t)(normal_y + y) * dst_stride +
                      (size_t)normal_x * bpt;

         if (identity) {
            memcpy(d, s, (size_t)width * bpt);
            continue;
         }
         for (unsigned x = 0; x < width; x++, s += src_bytes)
            for (unsigned j = 0; j < bpt; j++)
               *d++ = gather[j] == WC_GATHER_ZERO ? 0u :
                      gather[j] == WC_GATHER_ONE ? 255u : s[gather[j]];
      }
   } else {
      /* The RGBA8 decode into a scratch plane, then the pack. */
      uint8_t *rgba = malloc((size_t)pot_w * pot_h * 4u);

      if (!rgba)
         return false;
      if (!wildcat_vbuf_unpack_plane(view, src, src_stride, width, height,
                                     pot_w, pot_h, mirror_s, mirror_t,
                                     flip_y, mode, rgba)) {
         free(rgba);
         return false;
      }
      wildcat_vbuf_pack_texels(dst, rgba, (size_t)pot_w * pot_h, format);
      free(rgba);
      return true;
   }
   wildcat_vbuf_mirror_pad_plane(dst, bpt, width, height, pot_w, pot_h,
                                 mirror_s, mirror_t);
   return true;
}

/*
 * The fixed-function texture environment of a ONE-sampler draw, recognized
 * token by token.
 *
 * WHY IT HAS TO BE DONE THIS WAY.  Gallium has no fixed-function texture
 * environment: the GL state tracker compiles glTexEnv into the fragment
 * program, against the texture's BASE FORMAT, and hands the driver a shader.
 * The hardware, on the other hand, wants exactly the vendor's
 * (mode, base format) pair -- __C3ValidateTexturing picks a combine equation
 * and two operand-control words from a matrix indexed by both -- and the base
 * format is not recoverable from the resource: every texture reaches the
 * sampler as canonical RGBA8, so an ALPHA, LUMINANCE or INTENSITY image looks
 * exactly like an RGBA one by the time it is bound.  The program is the only
 * witness to either half.
 *
 * WHAT WAS WRONG BEFORE.  Only the two-or-three-instruction GL_REPLACE shape
 * was recognized; everything else fell through to GL_MODULATE with the base
 * format guessed from the sampler view.  That is silently WRONG for GL_BLEND
 * (rendered as a modulate), for GL_REPLACE over RGB/LUMINANCE/ALPHA (whose
 * programs are five instructions and so missed the old recognizer), and it is
 * a guess for the base format even when the mode happens to be right.  None of
 * it was counted or logged.  `tests/probe/glwctexenv` is that failure in one
 * picture.
 *
 * THE PROGRAMS.  All nine were dumped from the blade with WILDCAT_DUMP_FS=1,
 * driving glwctexenv over {MODULATE, REPLACE, BLEND} x the six legacy base
 * formats, twice -- once with glColor4f outside glBegin (the colour becomes an
 * FS constant) and once inside it (the colour becomes a COLOR varying).  Both
 * spellings of the primary colour appear below as `P`; `T` is the sampled
 * texel and `C` the environment colour.  Every program starts
 *
 *      MOV TEMP[t], IN[coord].xyxw        (optional -- see the 2-instruction
 *      TXP TEMP[t], TEMP[t], SAMP[u], 2D   GL_REPLACE form)
 *
 * and then:
 *
 *   MODULATE RGBA/LA/I  MUL OUT[0], T, P
 *   MODULATE RGB/L      MUL OUT[0].xyz, T.xyz, P.xyz ; MOV OUT[0].w, P.w
 *   MODULATE ALPHA      MUL OUT[0].w, T.w, P.w       ; MOV OUT[0].xyz, P.xyz
 *   REPLACE  RGBA/LA/I  (the TXP writes OUT[0] directly)
 *   REPLACE  RGB/L      MOV OUT[0].xyz, T.xyz        ; MOV OUT[0].w, P.w
 *   REPLACE  ALPHA      MOV OUT[0].xyz, P.xyz        ; MOV OUT[0].w, T.w
 *   BLEND    RGBA/LA    LRP OUT[0].xyz, T.xyz, C.xyz, P.xyz
 *                                                    ; MUL OUT[0].w, T.w, P.w
 *   BLEND    RGB/L      LRP OUT[0].xyz, T.xyz, C.xyz, P.xyz
 *                                                    ; MOV OUT[0].w, P.w
 *   BLEND    INTENSITY  LRP OUT[0], T, C, P
 *
 * GL_BLEND over GL_ALPHA is not in the list because GL defines it as the
 * GL_MODULATE ALPHA equation -- Cv = Cf, Av = Af*As -- and st/mesa emits
 * literally the same program.  The vendor agrees: its 0xbe2 arm reuses the
 * GL_MODULATE ALPHA triple.  So that case is already correct and needs no new
 * shape.
 *
 * GL_ADD (ABI 1.68) and GL_DECAL (ABI 1.71) were read later, from
 * probe/glwctexenv `dump` and WILDCAT_TRACE:
 *
 *   DECAL    RGBA       LRP OUT[0].xyz, T.wwww, T.xyz, P.xyz
 *                                                    ; MOV OUT[0].w, P.w
 *   DECAL    RGB        the GL_REPLACE RGB/L program (Cv = Ct, Av = Af)
 *
 * so over RGB st/mesa's program already is the GL_REPLACE RGB one, which is
 * also exactly the vendor's GL_DECAL RGB triple.  The interpolating program
 * names no base format, and GL defines GL_DECAL only over RGB and RGBA, so the
 * sampler view must say RGBA before it is taken (wildcat_vbuf_decal_view_ok).
 *
 * Anything that is not an exact match returns false, and the caller keeps what
 * it did before -- the same discipline as wildcat_vbuf_two_unit_modulate_shader
 * and wildcat_vbuf_fog_program.
 */

/* A whole-register source: no indirection, no negate/absolute, constant buffer
 * 0 if it is a constant at all. */
static bool
wildcat_tgsi_plain_src(const struct tgsi_full_src_register *src)
{
   return !src->Register.Indirect && !src->Register.Negate &&
          !src->Register.Absolute &&
          (!src->Register.Dimension ||
           (!src->Dimension.Indirect && src->Dimension.Index == 0));
}

static bool
wildcat_tgsi_src_xyz(const struct tgsi_full_src_register *src)
{
   return wildcat_tgsi_plain_src(src) &&
          src->Register.SwizzleX == TGSI_SWIZZLE_X &&
          src->Register.SwizzleY == TGSI_SWIZZLE_Y &&
          src->Register.SwizzleZ == TGSI_SWIZZLE_Z;
}

static bool
wildcat_tgsi_src_xyzw(const struct tgsi_full_src_register *src)
{
   return wildcat_tgsi_src_xyz(src) &&
          src->Register.SwizzleW == TGSI_SWIZZLE_W;
}

static bool
wildcat_tgsi_src_w(const struct tgsi_full_src_register *src)
{
   return wildcat_tgsi_plain_src(src) &&
          src->Register.SwizzleW == TGSI_SWIZZLE_W;
}

/* x, y and z all read .w: the scalar-broadcast source of an interpolation
 * weight. */
static bool
wildcat_tgsi_src_www(const struct tgsi_full_src_register *src)
{
   return wildcat_tgsi_plain_src(src) &&
          src->Register.SwizzleX == TGSI_SWIZZLE_W &&
          src->Register.SwizzleY == TGSI_SWIZZLE_W &&
          src->Register.SwizzleZ == TGSI_SWIZZLE_W;
}

static bool
wildcat_tgsi_is_temp(const struct tgsi_full_src_register *src, int temp)
{
   return src->Register.File == TGSI_FILE_TEMPORARY &&
          src->Register.Index == temp;
}

/*
 * The primary colour: a COLOR varying, or the FS constant st/mesa folded
 * glColor4f into.  `*slot` comes back as that constant's index, or -1 for the
 * varying -- the caller compares the two halves of a two-instruction tail so a
 * program that mixes them cannot be mistaken for one that does not.
 */
static bool
wildcat_tgsi_is_primary(const struct tgsi_full_src_register *src,
                        const struct tgsi_shader_info *info, int *slot)
{
   *slot = -1;
   if (src->Register.File == TGSI_FILE_CONSTANT) {
      *slot = src->Register.Index;
      return true;
   }
   return src->Register.File == TGSI_FILE_INPUT &&
          src->Register.Index >= 0 &&
          (unsigned)src->Register.Index < info->num_inputs &&
          info->input_semantic_name[src->Register.Index] ==
             TGSI_SEMANTIC_COLOR;
}

static bool
wildcat_tgsi_writes(const struct tgsi_full_instruction *inst, unsigned mask)
{
   return inst->Instruction.NumDstRegs == 1 &&
          !inst->Instruction.Saturate &&
          inst->Dst[0].Register.File == TGSI_FILE_OUTPUT &&
          inst->Dst[0].Register.Index == 0 &&
          !inst->Dst[0].Register.Indirect &&
          inst->Dst[0].Register.WriteMask == mask;
}

/*
 * ABI 1.52: GL_MODULATE with GL_SEPARATE_SPECULAR_COLOR, exactly as st builds
 * it (SOFTPIPE_DEBUG=fs on the host):
 *
 *   [MOV Tc, IN[tex]]            the optional coordinate copy
 *   TEX/TXP T0, Tc|IN, SAMP[u], 2D
 *   MOV T1.xyz, IN[COLOR1]
 *   MOV T1.w, IMM[0]             (0,0,0,0)
 *   MAD OUT[0], T0, IN[COLOR0], T1
 *   END
 *
 * i.e. texel x primary + (secondary, 0): the modulate over RGBA with the
 * specular added after it -- which is what the engine does with the four
 * separate-specular words, so the program is recognized as MODULATE/RGBA
 * with the flag set and the draw path arms those words.  Anything else
 * reading COLOR[1] keeps diverting.
 */
static bool
wildcat_vbuf_texenv_sepspec_program(const struct sp_fragment_shader_variant *fs,
                                    unsigned texture_unit,
                                    struct wildcat_texenv_program *out)
{
   const struct tgsi_shader_info *info;
   struct tgsi_parse_context parse;
   unsigned instruction = 0, i;
   int primary = -1, secondary = -1, t0 = -1, t1 = -1, tc = -1;
   bool match = true, imm_zero = false;

   if (!fs || !fs->tokens)
      return false;
   info = &fs->info;
   if (info->processor != MESA_SHADER_FRAGMENT ||
       info->num_outputs != 1 ||
       info->output_semantic_name[0] != TGSI_SEMANTIC_COLOR ||
       info->samplers_declared != (1u << texture_unit) ||
       info->immediate_count != 1 || info->uses_kill || info->writes_z ||
       (info->const_buffers_declared & ~1u) ||
       (info->num_instructions != 5 && info->num_instructions != 6) ||
       info->opcode_count[TGSI_OPCODE_TEX] +
             info->opcode_count[TGSI_OPCODE_TXP] != 1 ||
       info->opcode_count[TGSI_OPCODE_MOV] !=
             (info->num_instructions == 6 ? 3u : 2u) ||
       info->opcode_count[TGSI_OPCODE_MAD] != 1 ||
       info->opcode_count[TGSI_OPCODE_END] != 1)
      return false;
   for (i = 0; i < info->num_inputs; i++) {
      if (info->input_semantic_name[i] != TGSI_SEMANTIC_COLOR)
         continue;
      if (info->input_semantic_index[i] == 0)
         primary = (int)i;
      else if (info->input_semantic_index[i] == 1)
         secondary = (int)i;
   }
   if (primary < 0 || secondary < 0)
      return false;

   if (tgsi_parse_init(&parse, fs->tokens) != TGSI_PARSE_OK)
      return false;
   while (match && !tgsi_parse_end_of_tokens(&parse)) {
      const struct tgsi_full_instruction *inst;
      const struct tgsi_instruction *op;

      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type == TGSI_TOKEN_TYPE_IMMEDIATE) {
         const struct tgsi_full_immediate *im = &parse.FullToken.FullImmediate;

         imm_zero = true;
         for (i = 0; i < 4; i++)
            if (im->u[i].Uint != 0)
               imm_zero = false;
         continue;
      }
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;
      inst = &parse.FullToken.FullInstruction;
      op = &inst->Instruction;
      if (instruction == 0 && op->Opcode == TGSI_OPCODE_MOV &&
          info->num_instructions == 6) {
         match = op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[0].Register.File == TGSI_FILE_INPUT;
         tc = inst->Dst[0].Register.Index;
         instruction++;
         continue;
      }
      switch (instruction - (info->num_instructions == 6 ? 1u : 0u)) {
      case 0:
         match = (op->Opcode == TGSI_OPCODE_TEX ||
                  op->Opcode == TGSI_OPCODE_TXP) && op->Texture &&
                 inst->Texture.Texture == TGSI_TEXTURE_2D &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
                 inst->Src[1].Register.File == TGSI_FILE_SAMPLER &&
                 inst->Src[1].Register.Index == (int)texture_unit &&
                 (tc < 0 ? inst->Src[0].Register.File == TGSI_FILE_INPUT :
                           wildcat_tgsi_is_temp(&inst->Src[0], tc));
         t0 = inst->Dst[0].Register.Index;
         break;
      case 1:
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index != t0 &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZ &&
                 inst->Src[0].Register.File == TGSI_FILE_INPUT &&
                 inst->Src[0].Register.Index == secondary &&
                 inst->Src[0].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 inst->Src[0].Register.SwizzleY == TGSI_SWIZZLE_Y &&
                 inst->Src[0].Register.SwizzleZ == TGSI_SWIZZLE_Z &&
                 !inst->Src[0].Register.Negate &&
                 !inst->Src[0].Register.Absolute;
         t1 = inst->Dst[0].Register.Index;
         break;
      case 2:
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == t1 &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_W &&
                 inst->Src[0].Register.File == TGSI_FILE_IMMEDIATE &&
                 inst->Src[0].Register.Index == 0;
         break;
      case 3:
         match = op->Opcode == TGSI_OPCODE_MAD && !op->Saturate &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 3 &&
                 inst->Dst[0].Register.File == TGSI_FILE_OUTPUT &&
                 inst->Dst[0].Register.Index == 0 &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
                 wildcat_tgsi_is_temp(&inst->Src[0], t0) &&
                 wildcat_tgsi_src_xyzw(&inst->Src[0]) &&
                 inst->Src[1].Register.File == TGSI_FILE_INPUT &&
                 inst->Src[1].Register.Index == primary &&
                 wildcat_tgsi_src_xyzw(&inst->Src[1]) &&
                 wildcat_tgsi_is_temp(&inst->Src[2], t1) &&
                 wildcat_tgsi_src_xyzw(&inst->Src[2]) &&
                 !inst->Src[0].Register.Negate &&
                 !inst->Src[1].Register.Negate &&
                 !inst->Src[2].Register.Negate;
         break;
      case 4:
         match = op->Opcode == TGSI_OPCODE_END;
         break;
      default:
         match = false;
         break;
      }
      instruction++;
   }
   tgsi_parse_free(&parse);
   if (!match || !imm_zero || instruction != info->num_instructions)
      return false;
   out->env_mode = WC3C_TEXENV_MODULATE;
   out->base_format = WC3C_TEX_BASE_RGBA;
   out->env_color_slot = -1;
   out->primary_color_slot = -1;
   out->separate_specular = true;
   return true;
}

static bool
wildcat_vbuf_texenv_program(const struct sp_fragment_shader_variant *fs,
                            unsigned texture_unit,
                            struct wildcat_texenv_program *out)
{
   const struct tgsi_shader_info *info;
   struct tgsi_parse_context parse;
   struct tgsi_full_instruction tail[3];
   unsigned ntail = 0, instruction = 0;
   int temp = -1, primary = -1;
   bool have_tex = false, tex_to_out = false;
   bool match = true;

   if (!fs || !fs->tokens)
      return false;
   info = &fs->info;
   out->separate_specular = false;
   out->base_format_from_view = false;
   if (info->immediate_count == 1)
      return wildcat_vbuf_texenv_sepspec_program(fs, texture_unit, out);
   if (info->processor != MESA_SHADER_FRAGMENT ||
       info->num_outputs != 1 ||
       info->output_semantic_name[0] != TGSI_SEMANTIC_COLOR ||
       info->samplers_declared != (1u << texture_unit) ||
       info->immediate_count != 0 || info->uses_kill || info->writes_z ||
       (info->const_buffers_declared & ~1u) ||
       info->num_instructions < 2 || info->num_instructions > 6 ||
       info->opcode_count[TGSI_OPCODE_TEX] +
             info->opcode_count[TGSI_OPCODE_TXP] != 1 ||
       info->opcode_count[TGSI_OPCODE_END] != 1)
      return false;

   if (tgsi_parse_init(&parse, fs->tokens) != TGSI_PARSE_OK)
      return false;
   while (match && !tgsi_parse_end_of_tokens(&parse)) {
      const struct tgsi_full_instruction *inst;
      const struct tgsi_instruction *op;

      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;
      inst = &parse.FullToken.FullInstruction;
      op = &inst->Instruction;
      instruction++;

      if (op->Opcode == TGSI_OPCODE_END) {
         match = op->NumDstRegs == 0 && op->NumSrcRegs == 0 &&
                 instruction == info->num_instructions;
         break;
      }
      if (!have_tex) {
         /* The optional coordinate copy, then the fetch. */
         if (op->Opcode == TGSI_OPCODE_MOV && temp < 0 &&
             op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
             inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
             inst->Src[0].Register.File == TGSI_FILE_INPUT) {
            temp = inst->Dst[0].Register.Index;
            continue;
         }
         match = (op->Opcode == TGSI_OPCODE_TEX ||
                  op->Opcode == TGSI_OPCODE_TXP) && op->Texture &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Src[1].Register.File == TGSI_FILE_SAMPLER &&
                 inst->Src[1].Register.Index == (int)texture_unit &&
                 (temp < 0 ?
                     inst->Src[0].Register.File == TGSI_FILE_INPUT :
                     wildcat_tgsi_is_temp(&inst->Src[0], temp));
         if (match && inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY) {
            temp = inst->Dst[0].Register.Index;
         } else if (match && wildcat_tgsi_writes(inst, TGSI_WRITEMASK_XYZW)) {
            tex_to_out = true;
         } else {
            match = false;
         }
         have_tex = true;
         continue;
      }
      if (ntail < ARRAY_SIZE(tail))
         tail[ntail++] = *inst;
      else
         match = false;
   }
   tgsi_parse_free(&parse);
   if (!match || !have_tex)
      return false;

   out->env_color_slot = -1;
   out->primary_color_slot = -1;

   /* GL_REPLACE over RGBA / LUMINANCE_ALPHA / INTENSITY: the fetch IS the
    * output.  Nothing follows it, and no primary colour participates. */
   if (tex_to_out) {
      if (ntail)
         return false;
      out->env_mode = WC3C_TEXENV_REPLACE;
      out->base_format = WC3C_TEX_BASE_RGBA;
      return true;
   }
   if (ntail == 1) {
      const struct tgsi_full_instruction *i0 = &tail[0];

      /* MUL OUT[0], T, P -- GL_MODULATE over RGBA / LA / INTENSITY. */
      if (i0->Instruction.Opcode == TGSI_OPCODE_MUL &&
          i0->Instruction.NumSrcRegs == 2 &&
          wildcat_tgsi_writes(i0, TGSI_WRITEMASK_XYZW) &&
          wildcat_tgsi_is_temp(&i0->Src[0], temp) &&
          wildcat_tgsi_src_xyzw(&i0->Src[0]) &&
          wildcat_tgsi_src_xyzw(&i0->Src[1]) &&
          wildcat_tgsi_is_primary(&i0->Src[1], info, &primary)) {
         out->env_mode = WC3C_TEXENV_MODULATE;
         out->base_format = WC3C_TEX_BASE_RGBA;
         out->primary_color_slot = primary;
         return true;
      }
      /* LRP OUT[0], T, C, P -- GL_BLEND over INTENSITY, the one base format
       * whose alpha is interpolated toward the environment colour too. */
      if (i0->Instruction.Opcode == TGSI_OPCODE_LRP &&
          i0->Instruction.NumSrcRegs == 3 &&
          wildcat_tgsi_writes(i0, TGSI_WRITEMASK_XYZW) &&
          wildcat_tgsi_is_temp(&i0->Src[0], temp) &&
          wildcat_tgsi_src_xyzw(&i0->Src[0]) &&
          wildcat_tgsi_src_xyzw(&i0->Src[1]) &&
          wildcat_tgsi_src_xyzw(&i0->Src[2]) &&
          i0->Src[1].Register.File == TGSI_FILE_CONSTANT &&
          wildcat_tgsi_is_primary(&i0->Src[2], info, &primary)) {
         out->env_mode = WC3C_TEXENV_BLEND;
         out->base_format = WC3C_TEX_BASE_INTENSITY;
         out->env_color_slot = i0->Src[1].Register.Index;
         out->primary_color_slot = primary;
         return true;
      }
      /* ADD_SAT OUT[0], T, P -- ABI 1.68, GL_ADD over INTENSITY, the one base
       * format whose alpha is added too.  Captured from probe/glwctexenv. */
      if (i0->Instruction.Opcode == TGSI_OPCODE_ADD &&
          i0->Instruction.Saturate &&
          i0->Instruction.NumDstRegs == 1 &&
          i0->Instruction.NumSrcRegs == 2 &&
          i0->Dst[0].Register.File == TGSI_FILE_OUTPUT &&
          i0->Dst[0].Register.Index == 0 &&
          !i0->Dst[0].Register.Indirect &&
          i0->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
          wildcat_tgsi_is_temp(&i0->Src[0], temp) &&
          wildcat_tgsi_src_xyzw(&i0->Src[0]) &&
          wildcat_tgsi_src_xyzw(&i0->Src[1]) &&
          wildcat_tgsi_is_primary(&i0->Src[1], info, &primary)) {
         out->env_mode = WC3C_TEXENV_ADD;
         out->base_format = WC3C_TEX_BASE_INTENSITY;
         out->primary_color_slot = primary;
         return true;
      }
      return false;
   }
   if (ntail == 3) {
      /*
       * ABI 1.68, GL_ADD over RGB / LUMINANCE and over RGBA /
       * LUMINANCE_ALPHA, captured from probe/glwctexenv in this order:
       *
       *   ADD TEMP[s].xyz, T, P
       *   MOV_SAT OUT[0].xyz, TEMP[s].xyzx       the combiner's clamp
       *   MOV OUT[0].w, P.w                      RGB: Av = Af
       *   MUL OUT[0].w, T.wwww, P.wwww           RGBA: Av = Af * At
       *
       * (docs/11-textures.md section 11.10.2).  Over GL_ALPHA, GL_ADD
       * compiles to the GL_MODULATE ALPHA program and needs no arm.
       */
      const struct tgsi_full_instruction *sum = &tail[0], *clamp = &tail[1];
      const struct tgsi_full_instruction *alpha = &tail[2];
      int alpha_primary = -1;
      bool alpha_modulated;

      if (sum->Instruction.Opcode != TGSI_OPCODE_ADD ||
          sum->Instruction.Saturate ||
          sum->Instruction.NumDstRegs != 1 ||
          sum->Instruction.NumSrcRegs != 2 ||
          sum->Dst[0].Register.File != TGSI_FILE_TEMPORARY ||
          sum->Dst[0].Register.WriteMask != TGSI_WRITEMASK_XYZ ||
          !wildcat_tgsi_is_temp(&sum->Src[0], temp) ||
          !wildcat_tgsi_src_xyz(&sum->Src[0]) ||
          !wildcat_tgsi_src_xyz(&sum->Src[1]) ||
          !wildcat_tgsi_is_primary(&sum->Src[1], info, &primary))
         return false;
      if (clamp->Instruction.Opcode != TGSI_OPCODE_MOV ||
          !clamp->Instruction.Saturate ||
          clamp->Instruction.NumDstRegs != 1 ||
          clamp->Instruction.NumSrcRegs != 1 ||
          clamp->Dst[0].Register.File != TGSI_FILE_OUTPUT ||
          clamp->Dst[0].Register.Index != 0 ||
          clamp->Dst[0].Register.Indirect ||
          clamp->Dst[0].Register.WriteMask != TGSI_WRITEMASK_XYZ ||
          !wildcat_tgsi_is_temp(&clamp->Src[0], sum->Dst[0].Register.Index) ||
          !wildcat_tgsi_src_xyz(&clamp->Src[0]))
         return false;
      if (!wildcat_tgsi_writes(alpha, TGSI_WRITEMASK_W))
         return false;
      if (alpha->Instruction.Opcode == TGSI_OPCODE_MOV &&
          alpha->Instruction.NumSrcRegs == 1 &&
          wildcat_tgsi_src_w(&alpha->Src[0]) &&
          wildcat_tgsi_is_primary(&alpha->Src[0], info, &alpha_primary)) {
         alpha_modulated = false;
      } else if (alpha->Instruction.Opcode == TGSI_OPCODE_MUL &&
                 alpha->Instruction.NumSrcRegs == 2 &&
                 wildcat_tgsi_src_w(&alpha->Src[0]) &&
                 wildcat_tgsi_src_w(&alpha->Src[1]) &&
                 wildcat_tgsi_is_temp(&alpha->Src[0], temp) &&
                 wildcat_tgsi_is_primary(&alpha->Src[1], info,
                                         &alpha_primary)) {
         alpha_modulated = true;
      } else {
         return false;
      }
      if (primary != alpha_primary)
         return false;
      out->env_mode = WC3C_TEXENV_ADD;
      out->base_format = alpha_modulated ? WC3C_TEX_BASE_RGBA :
                                           WC3C_TEX_BASE_RGB;
      out->primary_color_slot = primary;
      return true;
   }
   if (ntail != 2)
      return false;

   /*
    * Two-instruction tails.  Nothing here depends on their order: the pair is
    * identified by which write mask each instruction carries, and both halves
    * must name the SAME primary colour, so a program that mixes a varying and
    * a constant cannot be mistaken for one that does not.
    */
   {
      const struct tgsi_full_instruction *rgb = NULL, *alpha = NULL;
      /* What the alpha half computes; it is what separates the base formats
       * that carry alpha from the ones that do not. */
      enum { A_PRIMARY, A_TEXEL, A_MODULATE } akind;
      int alpha_primary = -1;
      unsigned i;

      for (i = 0; i < 2; i++) {
         if (wildcat_tgsi_writes(&tail[i], TGSI_WRITEMASK_XYZ))
            rgb = &tail[i];
         else if (wildcat_tgsi_writes(&tail[i], TGSI_WRITEMASK_W))
            alpha = &tail[i];
      }
      if (!rgb || !alpha)
         return false;

      if (alpha->Instruction.Opcode == TGSI_OPCODE_MOV &&
          alpha->Instruction.NumSrcRegs == 1 &&
          wildcat_tgsi_src_w(&alpha->Src[0]) &&
          wildcat_tgsi_is_temp(&alpha->Src[0], temp)) {
         akind = A_TEXEL;
      } else if (alpha->Instruction.Opcode == TGSI_OPCODE_MOV &&
                 alpha->Instruction.NumSrcRegs == 1 &&
                 wildcat_tgsi_src_w(&alpha->Src[0]) &&
                 wildcat_tgsi_is_primary(&alpha->Src[0], info,
                                         &alpha_primary)) {
         akind = A_PRIMARY;
      } else if (alpha->Instruction.Opcode == TGSI_OPCODE_MUL &&
                 alpha->Instruction.NumSrcRegs == 2 &&
                 wildcat_tgsi_src_w(&alpha->Src[0]) &&
                 wildcat_tgsi_src_w(&alpha->Src[1]) &&
                 wildcat_tgsi_is_temp(&alpha->Src[0], temp) &&
                 wildcat_tgsi_is_primary(&alpha->Src[1], info,
                                         &alpha_primary)) {
         akind = A_MODULATE;
      } else {
         return false;
      }

      if (rgb->Instruction.Opcode == TGSI_OPCODE_MUL &&
          rgb->Instruction.NumSrcRegs == 2 &&
          akind == A_PRIMARY &&
          wildcat_tgsi_src_xyz(&rgb->Src[0]) &&
          wildcat_tgsi_src_xyz(&rgb->Src[1]) &&
          wildcat_tgsi_is_temp(&rgb->Src[0], temp) &&
          wildcat_tgsi_is_primary(&rgb->Src[1], info, &primary)) {
         /* MODULATE over RGB / LUMINANCE. */
         out->env_mode = WC3C_TEXENV_MODULATE;
         out->base_format = WC3C_TEX_BASE_RGB;
      } else if (rgb->Instruction.Opcode == TGSI_OPCODE_MOV &&
                 rgb->Instruction.NumSrcRegs == 1 &&
                 akind == A_PRIMARY &&
                 wildcat_tgsi_src_xyz(&rgb->Src[0]) &&
                 wildcat_tgsi_is_temp(&rgb->Src[0], temp)) {
         /* REPLACE over RGB / LUMINANCE. */
         out->env_mode = WC3C_TEXENV_REPLACE;
         out->base_format = WC3C_TEX_BASE_RGB;
         primary = alpha_primary;
      } else if (rgb->Instruction.Opcode == TGSI_OPCODE_MOV &&
                 rgb->Instruction.NumSrcRegs == 1 &&
                 (akind == A_TEXEL || akind == A_MODULATE) &&
                 wildcat_tgsi_src_xyz(&rgb->Src[0]) &&
                 wildcat_tgsi_is_primary(&rgb->Src[0], info, &primary)) {
         /*
          * ALPHA base: the texture has no colour, so RGB passes the primary
          * colour through.  A_TEXEL is GL_REPLACE (Av = As); A_MODULATE is
          * GL_MODULATE (Av = Af*As) -- and GL_BLEND, which GL defines as
          * exactly that equation over a base format with no colour, so it
          * compiles to the same program and needs no separate arm.
          */
         out->env_mode = akind == A_TEXEL ? WC3C_TEXENV_REPLACE :
                                            WC3C_TEXENV_MODULATE;
         out->base_format = WC3C_TEX_BASE_ALPHA;
         if (akind == A_TEXEL)
            alpha_primary = primary;
      } else if (rgb->Instruction.Opcode == TGSI_OPCODE_LRP &&
                 rgb->Instruction.NumSrcRegs == 3 &&
                 (akind == A_PRIMARY || akind == A_MODULATE) &&
                 wildcat_tgsi_src_xyz(&rgb->Src[0]) &&
                 wildcat_tgsi_src_xyz(&rgb->Src[1]) &&
                 wildcat_tgsi_src_xyz(&rgb->Src[2]) &&
                 wildcat_tgsi_is_temp(&rgb->Src[0], temp) &&
                 rgb->Src[1].Register.File == TGSI_FILE_CONSTANT &&
                 wildcat_tgsi_plain_src(&rgb->Src[1]) &&
                 wildcat_tgsi_is_primary(&rgb->Src[2], info, &primary)) {
         /*
          * GL_BLEND: RGB is lerp(fragment, environment, texel) -- TGSI LRP is
          * src0*src1 + (1 - src0)*src2, so src1 is the ENVIRONMENT colour and
          * src2 the fragment's.  The alpha half separates a base format that
          * carries alpha (A_MODULATE, Av = Af*As) from one that does not
          * (A_PRIMARY, Av = Af).
          */
         out->env_mode = WC3C_TEXENV_BLEND;
         out->base_format = akind == A_PRIMARY ? WC3C_TEX_BASE_RGB :
                                                 WC3C_TEX_BASE_RGBA;
         out->env_color_slot = rgb->Src[1].Register.Index;
      } else if (rgb->Instruction.Opcode == TGSI_OPCODE_LRP &&
                 rgb->Instruction.NumSrcRegs == 3 &&
                 akind == A_PRIMARY &&
                 wildcat_tgsi_is_temp(&rgb->Src[0], temp) &&
                 wildcat_tgsi_src_www(&rgb->Src[0]) &&
                 wildcat_tgsi_is_temp(&rgb->Src[1], temp) &&
                 wildcat_tgsi_src_xyz(&rgb->Src[1]) &&
                 wildcat_tgsi_src_xyz(&rgb->Src[2]) &&
                 wildcat_tgsi_is_primary(&rgb->Src[2], info, &primary)) {
         /*
          * ABI 1.71, GL_DECAL over RGBA: Cv = Cf*(1 - At) + Ct*At, Av = Af --
          * the texel's own alpha weighs the texel against the fragment, and
          * the alpha is the fragment's.  The view must be RGBA.
          */
         out->env_mode = WC3C_TEXENV_DECAL;
         out->base_format = WC3C_TEX_BASE_RGBA;
         out->base_format_from_view = true;
      } else {
         return false;
      }
      if (primary != alpha_primary)
         return false;
      out->primary_color_slot = primary;
      return true;
   }
}

/*
 * The two-unit GL_MODULATE fragment programs, recognized token by token.
 *
 * Gallium has no fixed-function texture environment -- the GL state tracker
 * compiles glTexEnv into the fragment program -- so nothing but the tokens can
 * tell a two-unit GL_MODULATE from any other two-sampler shader, and the tokens
 * cannot be derived.  These are the ones Quake III really emits, captured with
 * WILDCAT_DUMP_FS=1 and recorded in
 * docs/11-textures.md section 11.11:
 *
 *   0: MOV TEMP[0], IN[1].xyxw          coordinate for unit 0
 *   1: TXP TEMP[0], TEMP[0], SAMP[0], 2D
 *   2: MOV TEMP[1], IN[2].xyxw          coordinate for unit 1
 *   3: TXP TEMP[1], TEMP[1], SAMP[1], 2D
 *   4: MUL TEMP[0].xyz, TEMP[0], IN[0]  unit 0 modulates the vertex colour
 *   5: MUL OUT[0].xyz, TEMP[1].xyzx, TEMP[0].xyzx      unit 1 modulates that
 *   6: MOV OUT[0].w, IN[0].xxxw         alpha comes straight from the vertex
 *   7: END
 *
 * i.e. out.rgb = tex1(coord1) * (tex0(coord0) * colour), out.a = colour.a.
 *
 * THE ALPHA IS WHAT PINS EACH UNIT'S ENVIRONMENT.  Three forms have been
 * observed:
 *
 *   8 instructions, both MULs masked .xyz plus `MOV OUT[0].w, IN[colour].w`
 *       The RGB/LUMINANCE arm.  Passing the incoming alpha through unchanged is
 *       alpha_operand 0x81.  This is what Quake III emits, because its textures
 *       have no alpha.
 *   7 instructions, both MULs unmasked and no alpha MOV
 *       The RGBA arm, alpha_operand 0x21: the textures' alpha is multiplied in
 *       like every other channel.  This is what an RGBA texture gives.
 *   8 instructions, unit 0's MUL unmasked, unit 1's MUL masked .xyz, then
 *       `MOV OUT[0].w, TEMP[0].w`
 *       The mixed arm Quake III emits for an RGBA base texture under an RGB
 *       lightmap: unit 0 multiplies alpha and unit 1 passes it through.
 *
 * So the environment comes from the SHADER, not from the sampler views -- an
 * RGBA8 upload of an RGB texture still takes the RGB equation, because it is the
 * state tracker that decided whether alpha participates.  `base_rgb[u]`
 * reports the answer independently for each unit.
 *
 * On success `coord_input[u]` is the fragment INPUT index carrying hardware unit
 * u's coordinate, so the caller can resolve its semantic rather than assume one.
 * TEX is accepted alongside TXP for the same reason the single-unit recognizer
 * accepts it: with q = 1, which is all a fixed-function coordinate carries and
 * all the q-less ST layout can express, they compute the same fetch.
 *
 * Anything that is not an exact match returns false and falls back, silently and
 * safely -- the same discipline as wildcat_vbuf_texenv_program.
 */
static bool
wildcat_vbuf_two_unit_modulate_shader(
   const struct sp_fragment_shader_variant *fs, unsigned coord_input[2],
   bool base_rgb[2])
{
   const struct tgsi_shader_info *info;
   struct tgsi_parse_context parse;
   unsigned instruction = 0;
   int temp[2] = { -1, -1 };
   int colour_input = -1;
   bool alpha_from_vertex;
   bool unit0_alpha = false;
   bool match = true;

   if (!fs || !fs->tokens)
      return false;
   info = &fs->info;
   if (info->processor != MESA_SHADER_FRAGMENT ||
       info->num_inputs != 3 || info->num_outputs != 1 ||
       info->output_semantic_name[0] != TGSI_SEMANTIC_COLOR ||
       info->samplers_declared != 0x3u ||
       info->const_buffers_declared != 0 ||
       info->immediate_count != 0 || info->uses_kill ||
       (info->num_instructions != 8 && info->num_instructions != 7))
      return false;
   alpha_from_vertex = info->num_instructions == 8;
   if (info->opcode_count[TGSI_OPCODE_MOV] !=
          (alpha_from_vertex ? 3u : 2u) ||
       info->opcode_count[TGSI_OPCODE_TEX] +
             info->opcode_count[TGSI_OPCODE_TXP] != 2 ||
       info->opcode_count[TGSI_OPCODE_MUL] != 2 ||
       info->opcode_count[TGSI_OPCODE_END] != 1)
      return false;

   /* The colour input is named by its semantic, not by its position. */
   for (unsigned i = 0; i < info->num_inputs; i++)
      if (info->input_semantic_name[i] == TGSI_SEMANTIC_COLOR &&
          info->input_semantic_index[i] == 0)
         colour_input = (int)i;
   if (colour_input < 0)
      return false;

   if (tgsi_parse_init(&parse, fs->tokens) != TGSI_PARSE_OK)
      return false;
   while (match && !tgsi_parse_end_of_tokens(&parse)) {
      const struct tgsi_full_instruction *inst;
      const struct tgsi_instruction *op;
      unsigned unit;

      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;

      inst = &parse.FullToken.FullInstruction;
      op = &inst->Instruction;
      switch (instruction++) {
      case 0:
      case 2:
         /* The coordinate copy.  Only x, y and w are consumed by a 2D fetch, so
          * only those three swizzles are constrained; the captured .xyxw puts a
          * duplicate in z, which nothing reads. */
         unit = instruction == 1u ? 0u : 1u;
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
                 inst->Src[0].Register.File == TGSI_FILE_INPUT &&
                 inst->Src[0].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 inst->Src[0].Register.SwizzleY == TGSI_SWIZZLE_Y &&
                 inst->Src[0].Register.SwizzleW == TGSI_SWIZZLE_W &&
                 inst->Src[0].Register.Index != (unsigned)colour_input;
         if (!match)
            break;
         temp[unit] = inst->Dst[0].Register.Index;
         coord_input[unit] = inst->Src[0].Register.Index;
         match = unit == 0u || (temp[1] != temp[0] &&
                                coord_input[1] != coord_input[0]);
         break;
      case 1:
      case 3:
         /* The fetch, from the temporary just written, through the sampler whose
          * index IS the hardware unit (and the Cougar). */
         unit = instruction == 2u ? 0u : 1u;
         match = (op->Opcode == TGSI_OPCODE_TEX ||
                  op->Opcode == TGSI_OPCODE_TXP) && op->Texture &&
                 inst->Texture.Texture == TGSI_TEXTURE_2D &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == temp[unit] &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
                 inst->Src[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[0].Register.Index == temp[unit] &&
                 inst->Src[1].Register.File == TGSI_FILE_SAMPLER &&
                 inst->Src[1].Register.Index == unit;
         break;
      case 4:
         /* Unit 0 * vertex colour.  Seven instructions is the all-RGBA arm.
          * With eight, either RGB leaves vertex alpha for instruction 6 or
          * RGBA leaves the unit-0 product there for the mixed Quake III arm. */
         match = op->Opcode == TGSI_OPCODE_MUL &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == temp[0] &&
                 (inst->Dst[0].Register.WriteMask ==
                     (alpha_from_vertex ? TGSI_WRITEMASK_XYZ :
                                          TGSI_WRITEMASK_XYZW) ||
                  (alpha_from_vertex && inst->Dst[0].Register.WriteMask ==
                                           TGSI_WRITEMASK_XYZW)) &&
                 inst->Src[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[0].Register.Index == temp[0] &&
                 inst->Src[1].Register.File == TGSI_FILE_INPUT &&
                 inst->Src[1].Register.Index == (unsigned)colour_input;
         if (match)
            unit0_alpha = inst->Dst[0].Register.WriteMask ==
                             TGSI_WRITEMASK_XYZW;
         break;
      case 5:
         /* unit 1 * that, into the output. */
         match = op->Opcode == TGSI_OPCODE_MUL &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_OUTPUT &&
                 inst->Dst[0].Register.Index == 0 &&
                 inst->Dst[0].Register.WriteMask ==
                    (alpha_from_vertex ? TGSI_WRITEMASK_XYZ :
                                         TGSI_WRITEMASK_XYZW) &&
                 inst->Src[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[0].Register.Index == temp[1] &&
                 inst->Src[1].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[1].Register.Index == temp[0];
         break;
      case 6:
         if (!alpha_from_vertex) {
            match = op->Opcode == TGSI_OPCODE_END &&
                    op->NumDstRegs == 0 && op->NumSrcRegs == 0;
            break;
         }
         /* The RGB/RGB form passes vertex alpha.  The mixed RGBA/RGB form
          * passes unit 0's already-modulated alpha. */
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_OUTPUT &&
                 inst->Dst[0].Register.Index == 0 &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_W &&
                 wildcat_tgsi_src_w(&inst->Src[0]) &&
                 (unit0_alpha ?
                    wildcat_tgsi_is_temp(&inst->Src[0], temp[0]) :
                    (inst->Src[0].Register.File == TGSI_FILE_INPUT &&
                     inst->Src[0].Register.Index ==
                        (unsigned)colour_input));
         break;
      case 7:
         match = alpha_from_vertex && op->Opcode == TGSI_OPCODE_END &&
                 op->NumDstRegs == 0 && op->NumSrcRegs == 0;
         break;
      default:
         match = false;
         break;
      }
   }
   tgsi_parse_free(&parse);
   if (!match || instruction != info->num_instructions)
      return false;
   base_rgb[0] = !unit0_alpha;
   base_rgb[1] = alpha_from_vertex;
   return true;
}

/*
 * ABI 1.68: the two-unit GL_MODULATE x GL_ADD program -- unit 0 GL_MODULATE
 * over an RGBA base, unit 1 GL_ADD over an RGB base.  ioquake3 builds it when
 * it collapses an additive shader stage into a multitexture pass (multitexture
 * on and GL_ADD available), and Quake III: Team Arena's maps are full of it.
 * Captured from the live game (gdb, tgsi_dump_str on the diverted variant):
 *
 *   0: MOV TEMP[0], IN[1].xyxw
 *   1: TXP TEMP[0], TEMP[0], SAMP[0], 2D
 *   2: MOV TEMP[1], IN[2].xyxw
 *   3: TXP TEMP[1], TEMP[1], SAMP[1], 2D
 *   4: MUL TEMP[0], TEMP[0], IN[0]         unit 0 modulates the colour, alpha too
 *   5: ADD TEMP[1].xyz, TEMP[1], TEMP[0]   unit 1 adds its texel's RGB
 *   6: MOV_SAT OUT[0].xyz, TEMP[1].xyzx    the combiner's clamp
 *   7: MOV OUT[0].w, TEMP[0].xxxw          unit 1 passes unit 0's alpha on
 *   8: END
 *
 * i.e. out.rgb = sat(tex1.rgb + tex0.rgb * colour.rgb) and out.a = tex0.a *
 * colour.a: the RGBA GL_MODULATE arm on unit 0 and the RGB GL_ADD arm on unit
 * 1, whose alpha operand passes the previous stage's alpha through
 * (docs/11-textures.md section 11.10.2).
 *
 * When unit 0's texture is RGB too, the vertex alpha passes straight through
 * and the compiler fuses the product and the sum.  Captured from the same
 * game:
 *
 *   4: MAD TEMP[0].xyz, TEMP[0].xyzx, IN[0].xyzx, TEMP[1].xyzx
 *   5: MOV_SAT OUT[0].xyz, TEMP[0].xyzx
 *   6: MOV OUT[0].w, IN[0].xxxw
 *   7: END
 *
 * which is the RGB GL_MODULATE arm on unit 0.  `*unit0_rgb` says which of
 * the two was matched.  Only these two exact programs are taken; every other
 * GL_ADD combination keeps diverting.
 */
static bool
wildcat_vbuf_two_unit_add_shader(const struct sp_fragment_shader_variant *fs,
                                 unsigned coord_input[2], bool *unit0_rgb)
{
   const struct tgsi_shader_info *info;
   struct tgsi_parse_context parse;
   unsigned instruction = 0;
   enum { WC_ADD_FUSED = 16 };
   int temp[2] = { -1, -1 };
   int colour_input = -1;
   unsigned step;
   bool match = true, fused;

   if (!fs || !fs->tokens)
      return false;
   info = &fs->info;
   fused = info->num_instructions == 8;
   if (info->processor != MESA_SHADER_FRAGMENT ||
       info->num_inputs != 3 || info->num_outputs != 1 ||
       info->output_semantic_name[0] != TGSI_SEMANTIC_COLOR ||
       info->samplers_declared != 0x3u ||
       info->const_buffers_declared != 0 ||
       info->immediate_count != 0 || info->uses_kill ||
       (info->num_instructions != 9 && !fused) ||
       info->opcode_count[TGSI_OPCODE_MOV] != 4 ||
       info->opcode_count[TGSI_OPCODE_TEX] +
             info->opcode_count[TGSI_OPCODE_TXP] != 2 ||
       info->opcode_count[TGSI_OPCODE_MUL] != (fused ? 0u : 1u) ||
       info->opcode_count[TGSI_OPCODE_ADD] != (fused ? 0u : 1u) ||
       info->opcode_count[TGSI_OPCODE_MAD] != (fused ? 1u : 0u) ||
       info->opcode_count[TGSI_OPCODE_END] != 1)
      return false;

   for (unsigned i = 0; i < info->num_inputs; i++)
      if (info->input_semantic_name[i] == TGSI_SEMANTIC_COLOR &&
          info->input_semantic_index[i] == 0)
         colour_input = (int)i;
   if (colour_input < 0)
      return false;

   if (tgsi_parse_init(&parse, fs->tokens) != TGSI_PARSE_OK)
      return false;
   while (match && !tgsi_parse_end_of_tokens(&parse)) {
      const struct tgsi_full_instruction *inst;
      const struct tgsi_instruction *op;
      unsigned unit;

      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;

      inst = &parse.FullToken.FullInstruction;
      op = &inst->Instruction;
      /* Only the clamp saturates; anything else would change the sum. */
      if (op->Saturate != (instruction == (fused ? 5u : 6u))) {
         match = false;
         break;
      }
      /*
       * One numbering for both forms: the four-instruction prefix is shared,
       * and the fused form's tail (MAD, clamp, alpha, END) is numbered from
       * WC_ADD_FUSED so its cases cannot collide with the unfused ones.
       */
      step = instruction++;
      if (fused && step >= 4u)
         step += WC_ADD_FUSED - 4u;
      switch (step) {
      case 0:
      case 2:
         /* The coordinate copy, exactly as in the GL_MODULATE shapes. */
         unit = instruction == 1u ? 0u : 1u;
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
                 inst->Src[0].Register.File == TGSI_FILE_INPUT &&
                 wildcat_tgsi_plain_src(&inst->Src[0]) &&
                 inst->Src[0].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 inst->Src[0].Register.SwizzleY == TGSI_SWIZZLE_Y &&
                 inst->Src[0].Register.SwizzleW == TGSI_SWIZZLE_W &&
                 inst->Src[0].Register.Index != colour_input;
         if (!match)
            break;
         temp[unit] = inst->Dst[0].Register.Index;
         coord_input[unit] = inst->Src[0].Register.Index;
         match = unit == 0u || (temp[1] != temp[0] &&
                                coord_input[1] != coord_input[0]);
         break;
      case 1:
      case 3:
         unit = instruction == 2u ? 0u : 1u;
         match = (op->Opcode == TGSI_OPCODE_TEX ||
                  op->Opcode == TGSI_OPCODE_TXP) && op->Texture &&
                 inst->Texture.Texture == TGSI_TEXTURE_2D &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == temp[unit] &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
                 wildcat_tgsi_is_temp(&inst->Src[0], temp[unit]) &&
                 wildcat_tgsi_src_xyzw(&inst->Src[0]) &&
                 inst->Src[1].Register.File == TGSI_FILE_SAMPLER &&
                 inst->Src[1].Register.Index == (int)unit;
         break;
      case 4:
         /* Unit 0 * colour, all four channels: the RGBA MODULATE arm. */
         match = op->Opcode == TGSI_OPCODE_MUL &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == temp[0] &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
                 wildcat_tgsi_is_temp(&inst->Src[0], temp[0]) &&
                 wildcat_tgsi_src_xyzw(&inst->Src[0]) &&
                 inst->Src[1].Register.File == TGSI_FILE_INPUT &&
                 inst->Src[1].Register.Index == colour_input &&
                 wildcat_tgsi_src_xyzw(&inst->Src[1]);
         break;
      case 5:
         /* Unit 1's texel plus that, RGB only. */
         match = op->Opcode == TGSI_OPCODE_ADD &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == temp[1] &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZ &&
                 wildcat_tgsi_is_temp(&inst->Src[0], temp[1]) &&
                 wildcat_tgsi_src_xyz(&inst->Src[0]) &&
                 wildcat_tgsi_is_temp(&inst->Src[1], temp[0]) &&
                 wildcat_tgsi_src_xyz(&inst->Src[1]);
         break;
      case 6:
         /* The clamp, into the output's RGB. */
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_OUTPUT &&
                 inst->Dst[0].Register.Index == 0 &&
                 !inst->Dst[0].Register.Indirect &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZ &&
                 wildcat_tgsi_is_temp(&inst->Src[0], temp[1]) &&
                 wildcat_tgsi_src_xyz(&inst->Src[0]);
         break;
      case 7:
         /* Unit 0's modulated alpha, unchanged by unit 1. */
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumSrcRegs == 1 &&
                 wildcat_tgsi_writes(inst, TGSI_WRITEMASK_W) &&
                 wildcat_tgsi_is_temp(&inst->Src[0], temp[0]) &&
                 wildcat_tgsi_src_w(&inst->Src[0]);
         break;
      case 8:
         match = op->Opcode == TGSI_OPCODE_END &&
                 op->NumDstRegs == 0 && op->NumSrcRegs == 0;
         break;
      case WC_ADD_FUSED:
         /* unit 0 * colour + unit 1, RGB only: the RGB MODULATE arm, then
          * the RGB ADD arm. */
         match = op->Opcode == TGSI_OPCODE_MAD &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 3 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == temp[0] &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZ &&
                 wildcat_tgsi_is_temp(&inst->Src[0], temp[0]) &&
                 wildcat_tgsi_src_xyz(&inst->Src[0]) &&
                 inst->Src[1].Register.File == TGSI_FILE_INPUT &&
                 inst->Src[1].Register.Index == colour_input &&
                 wildcat_tgsi_src_xyz(&inst->Src[1]) &&
                 wildcat_tgsi_is_temp(&inst->Src[2], temp[1]) &&
                 wildcat_tgsi_src_xyz(&inst->Src[2]);
         break;
      case WC_ADD_FUSED + 1:
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_OUTPUT &&
                 inst->Dst[0].Register.Index == 0 &&
                 !inst->Dst[0].Register.Indirect &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZ &&
                 wildcat_tgsi_is_temp(&inst->Src[0], temp[0]) &&
                 wildcat_tgsi_src_xyz(&inst->Src[0]);
         break;
      case WC_ADD_FUSED + 2:
         /* The vertex alpha, untouched by either unit. */
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumSrcRegs == 1 &&
                 wildcat_tgsi_writes(inst, TGSI_WRITEMASK_W) &&
                 inst->Src[0].Register.File == TGSI_FILE_INPUT &&
                 inst->Src[0].Register.Index == colour_input &&
                 wildcat_tgsi_src_w(&inst->Src[0]);
         break;
      case WC_ADD_FUSED + 3:
         match = op->Opcode == TGSI_OPCODE_END &&
                 op->NumDstRegs == 0 && op->NumSrcRegs == 0;
         break;
      default:
         match = false;
         break;
      }
   }
   tgsi_parse_free(&parse);
   if (!match || instruction != info->num_instructions)
      return false;
   *unit0_rgb = fused;
   return true;
}

/*
 * The SECOND recognized two-sampler shape: Quake II's single-pass world --
 * GL_REPLACE base times GL_MODULATE lightmap, no colour varying, the alpha
 * folded into an FS constant (st/mesa folds the current colour the way it
 * folds glColor for one unit).  Captured with WILDCAT_DUMP_FS:
 *
 *   0: MOV TEMP[0], IN[0].xyxw
 *   1: TXP TEMP[0], TEMP[0], SAMP[0], 2D
 *   2: MOV TEMP[1], IN[1].xyxw
 *   3: TXP TEMP[1], TEMP[1], SAMP[1], 2D
 *   4: MOV TEMP[0].xyz, TEMP[0].xyzx
 *   5: MOV TEMP[0].w, CONST[0][0].xxxw
 *   6: MUL OUT[0], TEMP[1], TEMP[0]
 *   7: END
 *
 * Hardware mapping: the RGBA two-unit MODULATE with a CONSTANT colour
 * (1,1,1,A), A = the named constant's .w -- instruction 5 DISCARDS unit 0's
 * sampled alpha, while the engine's product would carry it, so this is
 * byte-exact only when unit 0's bound view has no alpha channel.  The call
 * sites enforce that against the view (Quake II's solid world textures
 * upload as GL_RGB); anything else keeps the C5 divert.
 */
static bool
wildcat_vbuf_two_unit_replace_shader(
   const struct sp_fragment_shader_variant *fs, unsigned coord_input[2],
   int *rgb_slot, int *alpha_slot)
{
   const struct tgsi_shader_info *info;
   struct tgsi_parse_context parse;
   unsigned instruction = 0;
   int temp[2] = { -1, -1 };
   bool match = true;

   if (!fs || !fs->tokens)
      return false;
   info = &fs->info;
   /* Instruction 4 is the rgb fold: a no-op MOV when the folded colour's
    * rgb is white, a MUL by CONST[0][slot].xyz otherwise -- so MOV/MUL
    * counts are 4/1 or 3/2. */
   if (info->processor != MESA_SHADER_FRAGMENT ||
       info->num_inputs != 2 || info->num_outputs != 1 ||
       info->output_semantic_name[0] != TGSI_SEMANTIC_COLOR ||
       info->samplers_declared != 0x3u ||
       info->const_buffers_declared != 0x1u ||
       info->immediate_count != 0 || info->uses_kill ||
       info->num_instructions != 8 ||
       info->opcode_count[TGSI_OPCODE_MOV] +
             info->opcode_count[TGSI_OPCODE_MUL] != 5 ||
       info->opcode_count[TGSI_OPCODE_MOV] < 3 ||
       info->opcode_count[TGSI_OPCODE_TEX] +
             info->opcode_count[TGSI_OPCODE_TXP] != 2 ||
       info->opcode_count[TGSI_OPCODE_END] != 1)
      return false;
   *rgb_slot = -1;

   if (tgsi_parse_init(&parse, fs->tokens) != TGSI_PARSE_OK)
      return false;
   while (match && !tgsi_parse_end_of_tokens(&parse)) {
      const struct tgsi_full_instruction *inst;
      const struct tgsi_instruction *op;
      unsigned unit;

      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;

      inst = &parse.FullToken.FullInstruction;
      op = &inst->Instruction;
      switch (instruction++) {
      case 0:
      case 2:
         /* The coordinate copy, exactly as the modulate form's. */
         unit = instruction == 1u ? 0u : 1u;
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
                 inst->Src[0].Register.File == TGSI_FILE_INPUT &&
                 inst->Src[0].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 inst->Src[0].Register.SwizzleY == TGSI_SWIZZLE_Y &&
                 inst->Src[0].Register.SwizzleW == TGSI_SWIZZLE_W;
         if (!match)
            break;
         temp[unit] = inst->Dst[0].Register.Index;
         coord_input[unit] = inst->Src[0].Register.Index;
         match = unit == 0u || (temp[1] != temp[0] &&
                                coord_input[1] != coord_input[0]);
         break;
      case 1:
      case 3:
         /* The fetch, sampler index == hardware unit. */
         unit = instruction == 2u ? 0u : 1u;
         match = (op->Opcode == TGSI_OPCODE_TEX ||
                  op->Opcode == TGSI_OPCODE_TXP) && op->Texture &&
                 inst->Texture.Texture == TGSI_TEXTURE_2D &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == temp[unit] &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
                 inst->Src[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[0].Register.Index == temp[unit] &&
                 inst->Src[1].Register.File == TGSI_FILE_SAMPLER &&
                 inst->Src[1].Register.Index == unit;
         break;
      case 4:
         /* The rgb fold.  White colour: the lowering's no-op self-copy
          * (MOV TEMP[0].xyz <- TEMP[0]).  Otherwise: the fold proper,
          * MUL TEMP[0].xyz <- TEMP[0] * CONST[0][slot].xyz. */
         match = op->NumDstRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == temp[0] &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZ &&
                 inst->Src[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[0].Register.Index == temp[0] &&
                 inst->Src[0].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 inst->Src[0].Register.SwizzleY == TGSI_SWIZZLE_Y &&
                 inst->Src[0].Register.SwizzleZ == TGSI_SWIZZLE_Z;
         if (!match)
            break;
         if (op->Opcode == TGSI_OPCODE_MOV) {
            match = op->NumSrcRegs == 1;
         } else {
            match = op->Opcode == TGSI_OPCODE_MUL &&
                    op->NumSrcRegs == 2 &&
                    inst->Src[1].Register.File == TGSI_FILE_CONSTANT &&
                    (!inst->Src[1].Register.Dimension ||
                     inst->Src[1].Dimension.Index == 0) &&
                    inst->Src[1].Register.SwizzleX == TGSI_SWIZZLE_X &&
                    inst->Src[1].Register.SwizzleY == TGSI_SWIZZLE_Y &&
                    inst->Src[1].Register.SwizzleZ == TGSI_SWIZZLE_Z;
            if (match)
               *rgb_slot = inst->Src[1].Register.Index;
         }
         break;
      case 5:
         /* The folded alpha: TEMP[0].w <- CONST[0][slot].w. */
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == temp[0] &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_W &&
                 inst->Src[0].Register.File == TGSI_FILE_CONSTANT &&
                 (!inst->Src[0].Register.Dimension ||
                  inst->Src[0].Dimension.Index == 0) &&
                 inst->Src[0].Register.SwizzleW == TGSI_SWIZZLE_W;
         if (match)
            *alpha_slot = inst->Src[0].Register.Index;
         break;
      case 6:
         /* The whole product, straight to the output. */
         match = op->Opcode == TGSI_OPCODE_MUL &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_OUTPUT &&
                 inst->Dst[0].Register.Index == 0 &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_XYZW &&
                 inst->Src[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[0].Register.Index == temp[1] &&
                 inst->Src[1].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[1].Register.Index == temp[0];
         break;
      case 7:
         match = op->Opcode == TGSI_OPCODE_END &&
                 op->NumDstRegs == 0 && op->NumSrcRegs == 0;
         break;
      default:
         match = false;
         break;
      }
   }
   tgsi_parse_free(&parse);
   return match && instruction == info->num_instructions;
}

static bool
wildcat_vbuf_bitmap_mask_shader(
   const struct sp_fragment_shader_variant *fs, unsigned texture_unit)
{
   const struct tgsi_shader_info *info;
   struct tgsi_parse_context parse;
   unsigned instruction = 0, immediate = 0;
   int temporary = -1;
   bool match = true;

   if (!fs || !fs->tokens)
      return false;
   info = &fs->info;
   if (info->processor != MESA_SHADER_FRAGMENT ||
       info->num_inputs != 1 || info->num_outputs != 1 ||
       info->output_semantic_name[0] != TGSI_SEMANTIC_COLOR ||
       info->samplers_declared != (1u << texture_unit) ||
       info->const_buffers_declared != 1 ||
       info->immediate_count != 2 || info->num_instructions != 6 ||
       !info->uses_kill ||
       info->opcode_count[TGSI_OPCODE_TEX] != 1 ||
       info->opcode_count[TGSI_OPCODE_FSNE] != 1 ||
       info->opcode_count[TGSI_OPCODE_AND] != 1 ||
       info->opcode_count[TGSI_OPCODE_KILL_IF] != 1 ||
       info->opcode_count[TGSI_OPCODE_MOV] != 1 ||
       info->opcode_count[TGSI_OPCODE_END] != 1)
      return false;

   if (tgsi_parse_init(&parse, fs->tokens) != TGSI_PARSE_OK)
      return false;
   while (match && !tgsi_parse_end_of_tokens(&parse)) {
      const struct tgsi_full_instruction *inst;
      const struct tgsi_instruction *op;

      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type == TGSI_TOKEN_TYPE_IMMEDIATE) {
         const struct tgsi_full_immediate *imm =
            &parse.FullToken.FullImmediate;

         if (immediate == 0) {
            match = imm->Immediate.DataType == TGSI_IMM_UINT32 &&
                    imm->u[0].Uint == 0 && imm->u[1].Uint == 0 &&
                    imm->u[2].Uint == 0 && imm->u[3].Uint == 0;
         } else if (immediate == 1) {
            match = imm->Immediate.DataType == TGSI_IMM_FLOAT32 &&
                    imm->u[0].Float == 1.0f && imm->u[1].Float == 0.0f &&
                    imm->u[2].Float == 0.0f && imm->u[3].Float == 0.0f;
         } else {
            match = false;
         }
         immediate++;
         continue;
      }
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;

      inst = &parse.FullToken.FullInstruction;
      op = &inst->Instruction;
      switch (instruction++) {
      case 0:
         match = op->Opcode == TGSI_OPCODE_TEX && op->Texture &&
                 inst->Texture.Texture == TGSI_TEXTURE_2D &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[0].Register.File == TGSI_FILE_INPUT &&
                 inst->Src[1].Register.File == TGSI_FILE_SAMPLER &&
                 inst->Src[1].Register.Index == texture_unit;
         temporary = inst->Dst[0].Register.Index;
         break;
      case 1:
         match = op->Opcode == TGSI_OPCODE_FSNE &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == temporary &&
                 inst->Dst[0].Register.WriteMask == TGSI_WRITEMASK_X &&
                 inst->Src[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[0].Register.Index == temporary &&
                 inst->Src[0].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 inst->Src[1].Register.File == TGSI_FILE_IMMEDIATE &&
                 inst->Src[1].Register.Index == 0;
         break;
      case 2:
         match = op->Opcode == TGSI_OPCODE_AND &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                 inst->Dst[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Dst[0].Register.Index == temporary &&
                 inst->Src[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[0].Register.Index == temporary &&
                 inst->Src[1].Register.File == TGSI_FILE_IMMEDIATE &&
                 inst->Src[1].Register.Index == 1;
         break;
      case 3:
         match = op->Opcode == TGSI_OPCODE_KILL_IF &&
                 op->NumDstRegs == 0 && op->NumSrcRegs == 1 &&
                 inst->Src[0].Register.File == TGSI_FILE_TEMPORARY &&
                 inst->Src[0].Register.Index == temporary &&
                 inst->Src[0].Register.Negate &&
                 inst->Src[0].Register.SwizzleX == TGSI_SWIZZLE_X &&
                 inst->Src[0].Register.SwizzleY == TGSI_SWIZZLE_X &&
                 inst->Src[0].Register.SwizzleZ == TGSI_SWIZZLE_X &&
                 inst->Src[0].Register.SwizzleW == TGSI_SWIZZLE_X;
         break;
      case 4:
         match = op->Opcode == TGSI_OPCODE_MOV &&
                 op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 inst->Dst[0].Register.File == TGSI_FILE_OUTPUT &&
                 inst->Dst[0].Register.Index == 0 &&
                 inst->Src[0].Register.File == TGSI_FILE_CONSTANT &&
                 inst->Src[0].Register.Index == 0;
         break;
      case 5:
         match = op->Opcode == TGSI_OPCODE_END &&
                 op->NumDstRegs == 0 && op->NumSrcRegs == 0;
         break;
      default:
         match = false;
         break;
      }
   }
   tgsi_parse_free(&parse);
   return match && instruction == 6 && immediate == 2;
}

static uint32_t
wildcat_vbuf_border_color(const struct pipe_sampler_view *view,
                          const struct pipe_sampler_state *samp)
{
   uint8_t rgba[4], swizzled[4];
   const unsigned swizzle[4] = {
      view->swizzle_r, view->swizzle_g, view->swizzle_b, view->swizzle_a,
   };

   for (unsigned i = 0; i < 4; i++) {
      float f = samp ? samp->border_color.f[i] : 0.0f;

      rgba[i] = (uint8_t)(CLAMP(f, 0.0f, 1.0f) * 255.0f + 0.5f);
   }
   for (unsigned i = 0; i < 4; i++)
      swizzled[i] = wildcat_vbuf_swizzle_byte(rgba, swizzle[i]);
   return swizzled[0] | (uint32_t)swizzled[1] << 8 |
          (uint32_t)swizzled[2] << 16 | (uint32_t)swizzled[3] << 24;
}

/*
 * GL_TEXTURE_ENV_COLOR, out of the fragment constant buffer and onto the wire.
 *
 * Same shape as wildcat_vbuf_fog_state: the recognizer named the slot, this
 * reads it.  The wire word is the vendor's own __glColorToULONG packing --
 * R in the low byte through A in the high one, each clamped and rounded -- and
 * wc3c_pack_blend_color is that routine, which is why the blend colour, the fog
 * colour, the border colour and this one all go through it.
 *
 * Returns false when the constant buffer is not big enough to hold the slot,
 * which makes the draw fall back rather than pack whatever is at that address.
 */
static bool
wildcat_vbuf_texenv_color(const struct wildcat_vbuf_render *wvr, int slot,
                          uint32_t *packed)
{
   const struct tgsi_exec_consts_info *ci =
      &wvr->softpipe->mapped_constants[MESA_SHADER_FRAGMENT][0];

   if (slot < 0 || !ci->ptr ||
       ci->size < (unsigned)(slot + 1) * 4 * sizeof(float))
      return false;
   *packed = wc3c_pack_blend_color((const float *)ci->ptr + slot * 4);
   return true;
}

static uint32_t
wildcat_vbuf_texture_base_format(enum pipe_format format,
                                 enum wildcat_tex_mode mode)
{
   /* The bitmap path expands its R8 mask to white RGB plus alpha coverage and
    * therefore intentionally uses the RGBA MODULATE equation. */
   if (mode == WILDCAT_TEX_MODE_BITMAP_MASK)
      return WC3C_TEX_BASE_RGBA;
   if (util_format_is_alpha(format))
      return WC3C_TEX_BASE_ALPHA;
   if (util_format_is_luminance_alpha(format))
      return WC3C_TEX_BASE_LUMINANCE_ALPHA;
   if (util_format_is_luminance(format))
      return WC3C_TEX_BASE_LUMINANCE;
   if (util_format_is_intensity(format))
      return WC3C_TEX_BASE_INTENSITY;
   return util_format_has_alpha(format) ? WC3C_TEX_BASE_RGBA :
                                          WC3C_TEX_BASE_RGB;
}

/*
 * Publish one logical sampler view as canonical RGBA8 hardware storage on
 * hardware unit `hw_unit`.  Returns false when this unit cannot be expressed, in
 * which case the CALLER decides what to tear down -- a failed unit 1 leaves a
 * perfectly good unit 0 behind, but the pair is no longer the program the shader
 * asked for, so the whole draw drops to untextured.
 *
 * Formats, including the legacy A/L/LA/I families and block-compressed color
 * formats, are decoded by Mesa's format library and then passed through the
 * sampler view's swizzle.  1D is lowered to 2D height one; 3D uses the native
 * 8x8x8 volume transport; cube uses the vendor's six-map bind record.  The
 * selected first mip level is uploaded, with each axis edge-padded to a POT.
 *
 * `env_mode` comes from the recognized SHADER, never from the resource.  So does
 * The fs_memo lookup: find the cached verdict for (variant, kind), or hand
 * back a slot to fill.  Returns NULL only on a NULL variant.  `*hit` says
 * whether the slot already holds this key's verdict.  Round-robin eviction;
 * the cache is tiny and flushed whole by wildcat_delete_fs_state.
 */
static struct wc_fs_memo *
wildcat_vbuf_fs_memo(struct wildcat_vbuf_render *wvr,
                     const struct sp_fragment_shader_variant *fs,
                     enum wc_fs_memo_kind kind, bool *hit)
{
   struct wc_fs_memo *m;
   unsigned i;

   *hit = false;
   if (!fs)
      return NULL;
   for (i = 0; i < WC_FS_MEMO_MAX; i++)
      if (wvr->fs_memo[i].variant == fs && wvr->fs_memo[i].kind == kind) {
         *hit = true;
         return &wvr->fs_memo[i];
      }
   m = &wvr->fs_memo[wvr->fs_memo_next++ % WC_FS_MEMO_MAX];
   m->variant = fs;
   m->kind = kind;
   m->ok = false;
   return m;
}

/*
 * ABI 1.93: GL_COMBINE, read by what the program COMPUTES.
 *
 * st/mesa compiles glTexEnv(GL_COMBINE) through NIR (ff_fragment_shader.c
 * emit_combine), and what reaches softpipe has been optimised: the shape moves
 * with every function, source, operand and scale, and with which of them happen
 * to coincide.  So instead of matching tokens, the program is evaluated on a
 * set of inputs -- the sampled texel, the primary colour and the constants --
 * and every configuration the vendor's combiner can take
 * (wc3c_tex_combine_words, __C3ValidateTexturing's 0x8570 arm) is evaluated as
 * GL defines it on the same inputs.  A configuration that agrees on all of them
 * computes the program's function.  RGB and alpha are searched separately, as
 * GL specifies them separately.
 *
 * The evaluator knows the ALU subset fixed-function programs use and refuses
 * anything else, so an unknown program diverts exactly as before.
 */
#define WC_FS_EVAL_TEMPS	32u
#define WC_FS_EVAL_CONSTS	32u
#define WC_FS_EVAL_IMMS		16u
#define WC_FS_EVAL_INSTS	48u
#define WC_FS_EVAL_VECTORS	16u

struct wc_fs_eval_src {
   unsigned file, index, swizzle[4];
   bool negate, absolute;
};

struct wc_fs_eval_inst {
   unsigned opcode;
   bool saturate;
   unsigned dst_file, dst_index, write_mask;
   unsigned nsrc;
   struct wc_fs_eval_src src[3];
};

struct wc_fs_eval_program {
   unsigned ninst;
   struct wc_fs_eval_inst inst[WC_FS_EVAL_INSTS];
   float imm[WC_FS_EVAL_IMMS][4];
   int color_input;		/* IN index of COLOR[0], -1 none */
   unsigned color_output;	/* OUT index of COLOR[0] */
   uint32_t const_read;		/* CONST[0] slots read */
   /* The IN each sampler's coordinate comes from -- directly, or through one
    * MOV into the temporary the sample reads -- else -1; or the CONST[0] slot
    * a coordinate st/mesa folded comes from, else -1 (wc_fs_eval_coord). */
   int coord_input[2];
   int coord_const[2];
};

/* The program's inputs for one evaluation; texel[s] is what sampler s
 * returns. */
struct wc_fs_eval_in {
   float texel[2][4];
   float color[4];
   float konst[WC_FS_EVAL_CONSTS][4];
};

/*
 * Where a sample instruction's coordinate comes from: an IN (*input) or, for
 * a 2D sample, a constant st/mesa folded a glTexCoord set outside glBegin
 * into (*konst).  The evaluator never looks at a coordinate -- the texel is an
 * input of its own -- so the coordinate the hardware is given, the vertex
 * texcoord feeding that IN, must be exactly what the program samples at:
 * every component the sample uses (x, y, and w for a projective one; z too in
 * 3D and on a cube) must be that component of one IN or CONST, read directly
 * or through the latest MOV into the temporary.  That is every form st/mesa
 * writes -- IN.xyxw moved for a 2D TXP, IN itself for 3D, IN.xyzz for a cube,
 * IN for its own blits -- and a swizzled or computed coordinate fails closed.
 * Other targets (1D, rectangles, arrays, shadow) are left to the shape
 * readers.
 */
static bool
wc_fs_eval_coord(const struct wc_fs_eval_program *p,
                 const struct wc_fs_eval_inst *in,
                 const struct tgsi_full_instruction *fi,
                 int *input, int *konst)
{
   const struct wc_fs_eval_src *c = &in->src[0];
   const struct wc_fs_eval_inst *mov = NULL;
   unsigned used, file;
   int index;

   *input = *konst = -1;
   if (in->nsrc != 2 || in->src[1].file != TGSI_FILE_SAMPLER ||
       in->src[1].index >= 2u || in->saturate || !fi->Instruction.Texture ||
       fi->Texture.NumOffsets || c->negate || c->absolute)
      return false;
   switch (fi->Texture.Texture) {
   case TGSI_TEXTURE_2D:
      used = TGSI_WRITEMASK_XY;
      break;
   case TGSI_TEXTURE_3D:
      used = TGSI_WRITEMASK_XYZ;
      break;
   case TGSI_TEXTURE_CUBE:
      if (in->opcode == TGSI_OPCODE_TXP)
         return false;
      used = TGSI_WRITEMASK_XYZ;
      break;
   default:
      return false;
   }
   if (in->opcode == TGSI_OPCODE_TXP)
      used |= TGSI_WRITEMASK_W;
   if (c->file == TGSI_FILE_TEMPORARY) {
      /* The instruction itself is p->inst[p->ninst - 1]. */
      for (unsigned j = p->ninst - 1; j-- > 0;)
         if (p->inst[j].dst_file == TGSI_FILE_TEMPORARY &&
             p->inst[j].dst_index == c->index) {
            mov = &p->inst[j];
            break;
         }
      if (!mov || mov->opcode != TGSI_OPCODE_MOV || mov->saturate ||
          mov->src[0].negate || mov->src[0].absolute)
         return false;
      file = mov->src[0].file;
      index = (int)mov->src[0].index;
   } else {
      file = c->file;
      index = (int)c->index;
   }
   for (unsigned k = 0; k < 4; k++) {
      unsigned from = c->swizzle[k];

      if (!(used & (1u << k)))
         continue;
      if (mov) {
         if (!(mov->write_mask & (1u << from)))
            return false;
         from = mov->src[0].swizzle[from];
      }
      if (from != k)
         return false;
   }
   if (file == TGSI_FILE_INPUT)
      *input = index;
   else if (file == TGSI_FILE_CONSTANT &&
            fi->Texture.Texture == TGSI_TEXTURE_2D)
      *konst = index;
   else
      return false;
   return true;
}

/* `samplers` is the exact samplers_declared mask the program must have; it
 * may sample each of them at most once. */
static bool
wc_fs_eval_decode(const struct sp_fragment_shader_variant *fs,
                  unsigned samplers, struct wc_fs_eval_program *p)
{
   const struct tgsi_shader_info *info = &fs->info;
   struct tgsi_parse_context parse;
   unsigned nimm = 0;
   bool ok = true;

   memset(p, 0, sizeof(*p));
   p->color_input = -1;
   p->coord_input[0] = p->coord_input[1] = -1;
   p->coord_const[0] = p->coord_const[1] = -1;
   if (info->processor != MESA_SHADER_FRAGMENT || info->num_outputs != 1 ||
       info->output_semantic_name[0] != TGSI_SEMANTIC_COLOR ||
       !samplers || (samplers & ~3u) ||
       info->samplers_declared != samplers ||
       info->uses_kill || info->writes_z ||
       (info->const_buffers_declared & ~1u) ||
       /* Fewer is fine: a declared and bound sampler no source names -- a
        * combiner of the primary colour and the constant. */
       info->opcode_count[TGSI_OPCODE_TEX] +
          info->opcode_count[TGSI_OPCODE_TXP] >
          (unsigned)util_bitcount(samplers) ||
       info->num_instructions > WC_FS_EVAL_INSTS)
      return false;
   for (unsigned i = 0; i < info->num_inputs; i++) {
      if (info->input_semantic_name[i] == TGSI_SEMANTIC_COLOR &&
          info->input_semantic_index[i] == 0)
         p->color_input = (int)i;
      else if (info->input_semantic_name[i] != TGSI_SEMANTIC_TEXCOORD &&
               info->input_semantic_name[i] != TGSI_SEMANTIC_GENERIC)
         return false;	/* fog, the secondary colour, the position ... */
   }
   if (tgsi_parse_init(&parse, fs->tokens) != TGSI_PARSE_OK)
      return false;
   while (ok && !tgsi_parse_end_of_tokens(&parse)) {
      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type == TGSI_TOKEN_TYPE_IMMEDIATE) {
         const struct tgsi_full_immediate *im = &parse.FullToken.FullImmediate;

         /* nir_to_tgsi declares float immediates as UINT32 holding the
          * float's bits ({1073741824, 1065353216} is {2.0, 1.0}); the union
          * reads them the same way whatever the declared type. */
         if (nimm >= WC_FS_EVAL_IMMS ||
             (im->Immediate.DataType != TGSI_IMM_FLOAT32 &&
              im->Immediate.DataType != TGSI_IMM_UINT32 &&
              im->Immediate.DataType != TGSI_IMM_INT32)) {
            ok = false;
            break;
         }
         for (unsigned c = 0; c < 4; c++)
            p->imm[nimm][c] = c < im->Immediate.NrTokens - 1 ?
                              im->u[c].Float : 0.0f;
         nimm++;
      } else if (parse.FullToken.Token.Type == TGSI_TOKEN_TYPE_DECLARATION) {
         const struct tgsi_full_declaration *d =
            &parse.FullToken.FullDeclaration;

         if (d->Declaration.File == TGSI_FILE_TEMPORARY &&
             d->Range.Last >= WC_FS_EVAL_TEMPS)
            ok = false;
         if (d->Declaration.File == TGSI_FILE_OUTPUT)
            p->color_output = d->Range.First;
      } else if (parse.FullToken.Token.Type ==
                 TGSI_TOKEN_TYPE_INSTRUCTION) {
         const struct tgsi_full_instruction *fi =
            &parse.FullToken.FullInstruction;
         struct wc_fs_eval_inst *in;

         if (fi->Instruction.Opcode == TGSI_OPCODE_END)
            break;
         if (p->ninst >= WC_FS_EVAL_INSTS || fi->Instruction.NumDstRegs != 1 ||
             fi->Dst[0].Register.Indirect ||
             (fi->Dst[0].Register.File != TGSI_FILE_TEMPORARY &&
              fi->Dst[0].Register.File != TGSI_FILE_OUTPUT)) {
            ok = false;
            break;
         }
         switch (fi->Instruction.Opcode) {
         case TGSI_OPCODE_MOV: case TGSI_OPCODE_MUL: case TGSI_OPCODE_ADD:
         case TGSI_OPCODE_MAD: case TGSI_OPCODE_FMA: case TGSI_OPCODE_LRP:
         case TGSI_OPCODE_DP2: case TGSI_OPCODE_DP3: case TGSI_OPCODE_DP4:
         case TGSI_OPCODE_MAX: case TGSI_OPCODE_MIN:
         case TGSI_OPCODE_TEX: case TGSI_OPCODE_TXP:
            break;
         default:
            ok = false;
            break;
         }
         if (!ok)
            break;
         in = &p->inst[p->ninst++];
         in->opcode = fi->Instruction.Opcode;
         in->saturate = fi->Instruction.Saturate;
         in->dst_file = fi->Dst[0].Register.File;
         in->dst_index = fi->Dst[0].Register.Index;
         in->write_mask = fi->Dst[0].Register.WriteMask;
         in->nsrc = fi->Instruction.NumSrcRegs;
         if (in->dst_file == TGSI_FILE_TEMPORARY &&
             in->dst_index >= WC_FS_EVAL_TEMPS)
            ok = false;
         for (unsigned s = 0; s < in->nsrc && s < 3; s++) {
            const struct tgsi_full_src_register *sr = &fi->Src[s];
            struct wc_fs_eval_src *e = &in->src[s];

            e->file = sr->Register.File;
            e->index = sr->Register.Index;
            e->swizzle[0] = sr->Register.SwizzleX;
            e->swizzle[1] = sr->Register.SwizzleY;
            e->swizzle[2] = sr->Register.SwizzleZ;
            e->swizzle[3] = sr->Register.SwizzleW;
            e->negate = sr->Register.Negate;
            e->absolute = sr->Register.Absolute;
            if (sr->Register.Indirect ||
                (e->file == TGSI_FILE_CONSTANT &&
                 ((sr->Register.Dimension && sr->Dimension.Index) ||
                  e->index >= WC_FS_EVAL_CONSTS)) ||
                (e->file == TGSI_FILE_IMMEDIATE && e->index >= nimm) ||
                (e->file == TGSI_FILE_TEMPORARY &&
                 e->index >= WC_FS_EVAL_TEMPS))
               ok = false;
            else if (e->file != TGSI_FILE_CONSTANT &&
                     e->file != TGSI_FILE_TEMPORARY &&
                     e->file != TGSI_FILE_INPUT &&
                     e->file != TGSI_FILE_IMMEDIATE &&
                     e->file != TGSI_FILE_SAMPLER &&
                     e->file != TGSI_FILE_SAMPLER_VIEW)
               ok = false;
         }
         if (in->opcode == TGSI_OPCODE_TEX || in->opcode == TGSI_OPCODE_TXP) {
            const unsigned s = in->src[1].index & 1u;
            int input = -1, konst = -1;

            /* Each sampler is sampled at most once. */
            if (p->coord_input[s] >= 0 || p->coord_const[s] >= 0 ||
                !wc_fs_eval_coord(p, in, fi, &input, &konst))
               ok = false;
            p->coord_input[s] = input;
            p->coord_const[s] = konst;
         }
      }
   }
   tgsi_parse_free(&parse);
   if (!ok || !p->ninst)
      return false;
   /*
    * The constants that reach the output.  A sample's coordinate does not --
    * the texel is an input of the evaluation whatever it was sampled at -- and
    * a client that sets glTexCoord outside glBegin has st fold the coordinate
    * into a constant of its own, which must not count as a colour.  Walked
    * backwards over whole temporaries, a full write ending a value's life.
    */
   {
      uint32_t live = 0;

      for (unsigned i = p->ninst; i-- > 0;) {
         const struct wc_fs_eval_inst *ins = &p->inst[i];
         const bool tex = ins->opcode == TGSI_OPCODE_TEX ||
                          ins->opcode == TGSI_OPCODE_TXP;

         if (ins->dst_file == TGSI_FILE_TEMPORARY) {
            if (!(live & (1u << ins->dst_index)))
               continue;
            if (ins->write_mask == TGSI_WRITEMASK_XYZW)
               live &= ~(1u << ins->dst_index);
         }
         for (unsigned k = tex ? 1u : 0u; k < ins->nsrc && k < 3; k++) {
            const struct wc_fs_eval_src *e = &ins->src[k];

            if (e->file == TGSI_FILE_TEMPORARY)
               live |= 1u << e->index;
            else if (e->file == TGSI_FILE_CONSTANT)
               p->const_read |= 1u << e->index;
         }
      }
   }
   return true;
}

static void
wc_fs_eval_fetch(const struct wc_fs_eval_program *p,
                 const struct wc_fs_eval_in *in, const float temp[][4],
                 const struct wc_fs_eval_src *s, float v[4])
{
   const float zero[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
   const float *r = zero;

   switch (s->file) {
   case TGSI_FILE_TEMPORARY:
      r = temp[s->index];
      break;
   case TGSI_FILE_INPUT:
      /* A texture coordinate only ever feeds the sample, whose answer is
       * the input `texel` whatever it is. */
      r = (int)s->index == p->color_input ? in->color : zero;
      break;
   case TGSI_FILE_CONSTANT:
      r = in->konst[s->index];
      break;
   case TGSI_FILE_IMMEDIATE:
      r = p->imm[s->index];
      break;
   default:
      break;
   }
   for (unsigned c = 0; c < 4; c++) {
      float x = r[s->swizzle[c]];

      if (s->absolute)
         x = fabsf(x);
      v[c] = s->negate ? -x : x;
   }
}

static void
wc_fs_eval_run(const struct wc_fs_eval_program *p,
               const struct wc_fs_eval_in *in, float out[4])
{
   float temp[WC_FS_EVAL_TEMPS][4];

   memset(temp, 0, sizeof(temp));
   memset(out, 0, 4 * sizeof(float));
   for (unsigned i = 0; i < p->ninst; i++) {
      const struct wc_fs_eval_inst *ins = &p->inst[i];
      float a[4] = {0}, b[4] = {0}, c[4] = {0}, r[4];
      float *d = ins->dst_file == TGSI_FILE_OUTPUT ? out :
                 temp[ins->dst_index];

      if (ins->nsrc > 0)
         wc_fs_eval_fetch(p, in, (const float (*)[4])temp, &ins->src[0], a);
      if (ins->nsrc > 1)
         wc_fs_eval_fetch(p, in, (const float (*)[4])temp, &ins->src[1], b);
      if (ins->nsrc > 2)
         wc_fs_eval_fetch(p, in, (const float (*)[4])temp, &ins->src[2], c);
      for (unsigned k = 0; k < 4; k++) {
         switch (ins->opcode) {
         case TGSI_OPCODE_MOV: r[k] = a[k]; break;
         case TGSI_OPCODE_MUL: r[k] = a[k] * b[k]; break;
         case TGSI_OPCODE_ADD: r[k] = a[k] + b[k]; break;
         case TGSI_OPCODE_MAD:
         case TGSI_OPCODE_FMA: r[k] = a[k] * b[k] + c[k]; break;
         case TGSI_OPCODE_LRP: r[k] = a[k] * b[k] + (1.0f - a[k]) * c[k];
            break;
         case TGSI_OPCODE_DP2: r[k] = a[0] * b[0] + a[1] * b[1]; break;
         case TGSI_OPCODE_DP3:
            r[k] = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            break;
         case TGSI_OPCODE_DP4:
            r[k] = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
            break;
         case TGSI_OPCODE_MAX: r[k] = MAX2(a[k], b[k]); break;
         case TGSI_OPCODE_MIN: r[k] = MIN2(a[k], b[k]); break;
         case TGSI_OPCODE_TEX:
         case TGSI_OPCODE_TXP:
            r[k] = in->texel[ins->src[1].index & 1u][k];
            break;
         default: r[k] = 0.0f; break;
         }
         if (ins->saturate)
            r[k] = CLAMP(r[k], 0.0f, 1.0f);
      }
      for (unsigned k = 0; k < 4; k++)
         if (ins->write_mask & (1u << k))
            d[k] = r[k];
   }
}

/* Inputs the search compares on: half spread over [0, 1], half small enough
 * that no sum or scale saturates, from a fixed generator so a verdict is the
 * same every time. */
static void
wc_fs_eval_vectors(struct wc_fs_eval_in v[WC_FS_EVAL_VECTORS],
                   float tex[WC_FS_EVAL_VECTORS][4],
                   float col[WC_FS_EVAL_VECTORS][4],
                   float k[WC_FS_EVAL_VECTORS][4])
{
   uint32_t seed = 0x2545f491u;

   memset(v, 0, WC_FS_EVAL_VECTORS * sizeof(v[0]));
   for (unsigned i = 0; i < WC_FS_EVAL_VECTORS; i++) {
      const float span = i < WC_FS_EVAL_VECTORS / 2 ? 1.0f : 0.2f;

      for (unsigned c = 0; c < 4; c++) {
         seed = seed * 1103515245u + 12345u;
         tex[i][c] = span * (float)((seed >> 8) & 0xffffu) / 65535.0f;
         seed = seed * 1103515245u + 12345u;
         col[i][c] = span * (float)((seed >> 8) & 0xffffu) / 65535.0f;
         seed = seed * 1103515245u + 12345u;
         k[i][c] = span * (float)((seed >> 8) & 0xffffu) / 65535.0f;
      }
   }
}

/*
 * What a stage's sources hold on one input vector: GL_PREVIOUS, the primary
 * colour, the stage's GL_CONSTANT and its own texture.  On unit 0 the first two
 * are the same colour; on unit 1 GL_PREVIOUS is unit 0's result.
 */
struct wc_combine_vals {
   float prev[4], primary[4], konst[4], tex[4];
};

/* One argument of a combiner function, as GL defines it. */
static void
wc_combine_arg(unsigned source, unsigned operand,
               const struct wc_combine_vals *in, float out[4])
{
   const float *s = source >= WC3C_COMBINE_SRC_TEXTURE0 ? in->tex :
                    source == WC3C_COMBINE_SRC_CONSTANT ? in->konst :
                    source == WC3C_COMBINE_SRC_PRIMARY ? in->primary :
                    in->prev;

   for (unsigned c = 0; c < 4; c++) {
      switch (operand) {
      case WC3C_COMBINE_OP_COLOR: out[c] = s[c]; break;
      case WC3C_COMBINE_OP_ONE_MINUS_COLOR: out[c] = 1.0f - s[c]; break;
      case WC3C_COMBINE_OP_ALPHA: out[c] = s[3]; break;
      default: out[c] = 1.0f - s[3]; break;
      }
   }
}

/* GL's combiner function on channel `c`, scaled and clamped. */
static float
wc_combine_eval(unsigned func, unsigned scale, const float a[3][4],
                unsigned c)
{
   float r;

   switch (func) {
   case WC3C_COMBINE_REPLACE: r = a[0][c]; break;
   case WC3C_COMBINE_MODULATE: r = a[0][c] * a[1][c]; break;
   case WC3C_COMBINE_ADD: r = a[0][c] + a[1][c]; break;
   case WC3C_COMBINE_ADD_SIGNED: r = a[0][c] + a[1][c] - 0.5f; break;
   case WC3C_COMBINE_INTERPOLATE:
      r = a[0][c] * a[2][c] + a[1][c] * (1.0f - a[2][c]);
      break;
   case WC3C_COMBINE_SUBTRACT: r = a[0][c] - a[1][c]; break;
   default:		/* the DOT3 functions: scale does not apply */
      r = 4.0f * ((a[0][0] - 0.5f) * (a[1][0] - 0.5f) +
                  (a[0][1] - 0.5f) * (a[1][1] - 0.5f) +
                  (a[0][2] - 0.5f) * (a[1][2] - 0.5f));
      return CLAMP(r, 0.0f, 1.0f);
   }
   return CLAMP(r * (float)scale, 0.0f, 1.0f);
}

static unsigned
wc_combine_nargs(unsigned func)
{
   return func == WC3C_COMBINE_REPLACE ? 1u :
          func == WC3C_COMBINE_INTERPOLATE ? 3u : 2u;
}

/*
 * Search one channel group (RGB, `alpha` false; or alpha) for a function,
 * arguments and scale that reproduce `want` on every input vector.  First
 * match wins, simplest function first; any configuration that agrees computes
 * the same thing.
 */
static bool
wc_combine_search(bool alpha, unsigned nsources, const unsigned *sources,
                  const struct wc_combine_vals *vals, const float want[][4],
                  struct wc3c_tex_combine *out)
{
   static const unsigned scales[3] = { 1u, 2u, 4u };
   /* GL_DOT3_RGBA before GL_DOT3_RGB: a DOT3_RGBA program's RGB matches
    * DOT3_RGB too, and no alpha function can then reproduce its alpha. */
   static const unsigned funcs[8] = {
      WC3C_COMBINE_REPLACE, WC3C_COMBINE_MODULATE, WC3C_COMBINE_ADD,
      WC3C_COMBINE_ADD_SIGNED, WC3C_COMBINE_INTERPOLATE,
      WC3C_COMBINE_SUBTRACT, WC3C_COMBINE_DOT3_RGBA, WC3C_COMBINE_DOT3_RGB,
   };
   const unsigned nfuncs = alpha ? 6u : 8u;
   const unsigned nops = alpha ? 2u : 4u;
   const unsigned ops_base = alpha ? WC3C_COMBINE_OP_ALPHA :
                                     WC3C_COMBINE_OP_COLOR;
   const unsigned c0 = alpha ? 3u : 0u, c1 = alpha ? 4u : 3u;

   for (unsigned fi = 0; fi < nfuncs; fi++) {
      const unsigned func = funcs[fi];
      const unsigned nargs = wc_combine_nargs(func);
      const unsigned per_arg = nsources * nops;
      unsigned combos = 1;
      const bool dot3 = func >= WC3C_COMBINE_DOT3_RGB;

      for (unsigned i = 0; i < nargs; i++)
         combos *= per_arg;
      for (unsigned si = 0; si < (dot3 ? 1u : 3u); si++) {
         for (unsigned combo = 0; combo < combos; combo++) {
            unsigned src[3] = {0}, op[3] = {0}, rest = combo;
            bool match = true;

            for (unsigned i = 0; i < nargs; i++) {
               src[i] = sources[(rest % per_arg) / nops];
               op[i] = ops_base + rest % per_arg % nops;
               rest /= per_arg;
            }
            /* The DOT3 word carries no inversion: the vendor writes
             * 0x302d0021 whatever the operands, and the engine then takes
             * the dot product of the UNinverted arguments (glwccombine,
             * 2026-10-20) -- only the read-alpha bit, which lives in the
             * combine word, survives. */
            if (dot3 && (op[0] == WC3C_COMBINE_OP_ONE_MINUS_COLOR ||
                         op[0] == WC3C_COMBINE_OP_ONE_MINUS_ALPHA ||
                         op[1] == WC3C_COMBINE_OP_ONE_MINUS_COLOR ||
                         op[1] == WC3C_COMBINE_OP_ONE_MINUS_ALPHA))
               continue;
            for (unsigned v = 0; match && v < WC_FS_EVAL_VECTORS; v++) {
               float a[3][4];

               for (unsigned i = 0; i < nargs; i++)
                  wc_combine_arg(src[i], op[i], &vals[v], a[i]);
               /* GL_DOT3_RGBA writes alpha too: its RGB search checks all
                * four channels. */
               for (unsigned c = c0;
                    match && c < (func == WC3C_COMBINE_DOT3_RGBA ? 4u : c1);
                    c++)
                  match = fabsf(wc_combine_eval(func, scales[si], a, c) -
                                want[v][c]) < 1e-4f;
            }
            if (!match)
               continue;
            for (unsigned i = 0; i < 3; i++) {
               if (alpha) {
                  out->alpha_source[i] = i < nargs ? src[i] :
                     out->alpha_source[i];
                  out->alpha_operand[i] = i < nargs ? op[i] :
                     out->alpha_operand[i];
               } else {
                  out->rgb_source[i] = i < nargs ? src[i] : out->rgb_source[i];
                  out->rgb_operand[i] = i < nargs ? op[i] :
                     out->rgb_operand[i];
               }
            }
            if (alpha) {
               out->alpha_func = (uint8_t)func;
               out->alpha_scale = (uint8_t)scales[si];
            } else {
               out->rgb_func = (uint8_t)func;
               out->rgb_scale = (uint8_t)scales[si];
            }
            return true;
         }
      }
   }
   return false;
}

/*
 * The whole reader.  The constant slots the program reads are the
 * environment colour (GL_CONSTANT) and, when st/mesa folded a constant
 * glColor into one, the primary colour; with two slots, each assignment is
 * tried.  The texture is hardware unit 0 (a lone sampler is lowered onto it),
 * GL_PREVIOUS on unit 0 is the primary colour, and the primary colour is the
 * vendor's selector 0, as in its fixed arms.
 */
static bool
wildcat_vbuf_texenv_combine_program(const struct sp_fragment_shader_variant *fs,
                                    unsigned texture_unit,
                                    struct wildcat_texenv_program *out)
{
   struct wc_fs_eval_program *p;
   struct wc_fs_eval_in v[WC_FS_EVAL_VECTORS];
   float tex[WC_FS_EVAL_VECTORS][4], col[WC_FS_EVAL_VECTORS][4];
   float k[WC_FS_EVAL_VECTORS][4], want[WC_FS_EVAL_VECTORS][4];
   struct wc_combine_vals vals[WC_FS_EVAL_VECTORS];
   int slots[2] = { -1, -1 };
   unsigned nslots = 0;
   bool ok = false;

   if (!fs || !fs->tokens)
      return false;
   p = calloc(1, sizeof(*p));
   if (!p)
      return false;
   /* The sync gives the unit the vertex texcoord of its own index. */
   if (!wc_fs_eval_decode(fs, 1u << texture_unit, p) ||
       (p->coord_input[texture_unit & 1u] >= 0 &&
        fs->info.input_semantic_index[p->coord_input[texture_unit & 1u]] !=
           texture_unit))
      goto out;
   for (unsigned s = 0; s < WC_FS_EVAL_CONSTS; s++)
      if (p->const_read & (1u << s)) {
         if (nslots == 2)
            goto out;
         slots[nslots++] = (int)s;
      }
   wc_fs_eval_vectors(v, tex, col, k);
   for (unsigned i = 0; i < WC_FS_EVAL_VECTORS; i++) {
      memcpy(vals[i].prev, col[i], sizeof(col[i]));
      memcpy(vals[i].primary, col[i], sizeof(col[i]));
      memcpy(vals[i].konst, k[i], sizeof(k[i]));
      memcpy(vals[i].tex, tex[i], sizeof(tex[i]));
   }
   /* Assignment a: slot[a] is the environment colour, the other (if any) the
    * folded primary colour.  With no colour input and one slot, that slot may
    * be either. */
   for (unsigned a = 0; a < (nslots ? nslots : 1u) && !ok; a++) {
      for (unsigned primary_in_const = 0; primary_in_const < 2 && !ok;
           primary_in_const++) {
         const int k_slot = nslots ? slots[a] : -1;
         const int c_slot = nslots == 2 ? slots[a ^ 1u] : -1;
         const unsigned sources[3] = {
            WC3C_COMBINE_SRC_TEXTURE0, WC3C_COMBINE_SRC_PREVIOUS,
            WC3C_COMBINE_SRC_CONSTANT,
         };
         struct wc3c_tex_combine c = {
            .rgb_source = { WC3C_COMBINE_SRC_TEXTURE0,
                            WC3C_COMBINE_SRC_PREVIOUS,
                            WC3C_COMBINE_SRC_CONSTANT },
            .alpha_source = { WC3C_COMBINE_SRC_TEXTURE0,
                              WC3C_COMBINE_SRC_PREVIOUS,
                              WC3C_COMBINE_SRC_CONSTANT },
            .rgb_operand = { WC3C_COMBINE_OP_COLOR, WC3C_COMBINE_OP_COLOR,
                             WC3C_COMBINE_OP_ALPHA },
            .alpha_operand = { WC3C_COMBINE_OP_ALPHA, WC3C_COMBINE_OP_ALPHA,
                               WC3C_COMBINE_OP_ALPHA },
            .rgb_scale = 1, .alpha_scale = 1,
         };
         /* A lone slot standing for the primary colour (no COLOR input). */
         const bool lone_primary = primary_in_const && nslots == 1 &&
                                   p->color_input < 0;

         if (primary_in_const && !lone_primary)
            continue;
         for (unsigned i = 0; i < WC_FS_EVAL_VECTORS; i++) {
            memcpy(v[i].texel[texture_unit & 1u], tex[i], sizeof(tex[i]));
            memcpy(v[i].color, col[i], sizeof(col[i]));
            if (lone_primary)
               memcpy(v[i].konst[slots[0]], col[i], sizeof(col[i]));
            else if (k_slot >= 0)
               memcpy(v[i].konst[k_slot], k[i], sizeof(k[i]));
            if (c_slot >= 0)
               memcpy(v[i].konst[c_slot], col[i], sizeof(col[i]));
            wc_fs_eval_run(p, &v[i], want[i]);
         }
         if (!wc_combine_search(false, (k_slot >= 0 && !lone_primary) ? 3u :
                                2u, sources, vals, want, &c))
            continue;
         if (c.rgb_func != WC3C_COMBINE_DOT3_RGBA &&
             !wc_combine_search(true, (k_slot >= 0 && !lone_primary) ? 3u :
                                2u, sources, vals, want, &c))
            continue;
         out->env_mode = WC3C_TEXENV_COMBINE;
         out->base_format = WC3C_TEX_BASE_RGBA;
         out->env_color_slot = lone_primary ? -1 : k_slot;
         out->primary_color_slot = lone_primary ? slots[0] : c_slot;
         out->combine = c;
         out->coord_const_slot = p->coord_const[texture_unit & 1u];
         ok = true;
      }
   }
out:
   free(p);
   return ok;
}

/*
 * ABI 1.96: the LOD bias on the engine.  WILDCAT_LOD_BIAS=0 leaves it out, and
 * draws a bias would change divert, for A/B.
 */
static bool
wildcat_vbuf_lod_bias(const struct wildcat_vbuf_render *wvr)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_LOD_BIAS", true);
   return cached && wvr->cs.lod_bias_supported;
}

/*
 * ABI 1.95: a mip chain on a 3D texture.  WILDCAT_MIPMAP_3D=0 keeps the base
 * level alone, and such draws divert, for A/B.
 */
static bool
wildcat_vbuf_mipmap_3d(const struct wildcat_vbuf_render *wvr)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_MIPMAP_3D", true);
   return cached && wvr->cs.mipmap_3d_supported;
}

/*
 * ABI 1.94: a mip chain on each unit of a two-unit draw.
 * WILDCAT_TWO_UNIT_MIPMAP=0 binds level 0 alone there, as before, for A/B.
 */
static bool
wildcat_vbuf_two_unit_mipmap(const struct wildcat_vbuf_render *wvr)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_TWO_UNIT_MIPMAP", true);
   return cached && wvr->cs.two_unit_mipmap_supported;
}

static bool
wildcat_texenv_combine_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_TEXENV_COMBINE", true);
   return cached != 0;
}

static bool
wildcat_vbuf_texenv_program_memo(struct wildcat_vbuf_render *wvr,
                                 const struct sp_fragment_shader_variant *fs,
                                 unsigned texture_unit,
                                 struct wildcat_texenv_program *out)
{
   bool hit;
   struct wc_fs_memo *m = wildcat_vbuf_fs_memo(
      wvr, fs, texture_unit ? WC_FS_MEMO_TEXENV1 : WC_FS_MEMO_TEXENV0, &hit);

   if (!m)
      return false;
   if (!hit) {
      m->ok = wildcat_vbuf_texenv_program(fs, texture_unit, &m->u.texenv);
      /* The shape readers take an IN coordinate only. */
      m->u.texenv.coord_const_slot = -1;
      /* A kernel before ABI 1.68 refuses the GL_ADD triples outright, and one
       * before 1.71 the GL_DECAL RGBA triple. */
      if (m->ok && m->u.texenv.env_mode == WC3C_TEXENV_ADD &&
          !wvr->cs.texenv_add_supported)
         m->ok = false;
      if (m->ok && m->u.texenv.env_mode == WC3C_TEXENV_DECAL &&
          !wvr->cs.texenv_decal_supported)
         m->ok = false;
      /* ABI 1.93: no shape matched -- read it by what it computes. */
      if (!m->ok && wvr->cs.texenv_combine_supported &&
          wildcat_texenv_combine_enabled()) {
         m->ok = wildcat_vbuf_texenv_combine_program(fs, texture_unit,
                                                     &m->u.texenv);
         if (m->ok)
            wildcat_drops.texenv_combine_reads++;
      }
   }
   if (m->ok)
      *out = m->u.texenv;
   return m->ok;
}

/*
 * GL 1.3 table 3.21 for one unit of a fixed environment: `mode` a WC3C_TEXENV_
 * fixed mode, `base` WC3C_TEX_BASE_ALPHA, _RGB, _RGBA or _INTENSITY.  These
 * are the vendor matrix's own classes (section 11.10.2): LUMINANCE draws the
 * RGB equations and LUMINANCE_ALPHA the RGBA ones, the texel being expanded to
 * RGBA already.  `p` is the previous colour, `t` the texel, `k` the unit's
 * GL_TEXTURE_ENV_COLOR.
 */
static void
wc_texenv_eval(uint32_t mode, uint32_t base, const float p[4],
               const float t[4], const float k[4], float o[4])
{
   const bool rgb = base != WC3C_TEX_BASE_ALPHA;
   const bool a = base != WC3C_TEX_BASE_RGB;
   const bool i = base == WC3C_TEX_BASE_INTENSITY;

   for (unsigned c = 0; c < 3; c++) {
      switch (mode) {
      case WC3C_TEXENV_REPLACE: o[c] = rgb ? t[c] : p[c]; break;
      case WC3C_TEXENV_MODULATE: o[c] = rgb ? p[c] * t[c] : p[c]; break;
      case WC3C_TEXENV_ADD:
         o[c] = rgb ? CLAMP(p[c] + t[c], 0.0f, 1.0f) : p[c];
         break;
      case WC3C_TEXENV_BLEND:
         o[c] = rgb ? p[c] * (1.0f - t[c]) + k[c] * t[c] : p[c];
         break;
      default:		/* GL_DECAL, over RGB or RGBA only */
         o[c] = a ? p[c] * (1.0f - t[3]) + t[c] * t[3] : t[c];
         break;
      }
   }
   switch (mode) {
   case WC3C_TEXENV_REPLACE: o[3] = a ? t[3] : p[3]; break;
   case WC3C_TEXENV_ADD:
      o[3] = i ? CLAMP(p[3] + t[3], 0.0f, 1.0f) : a ? p[3] * t[3] : p[3];
      break;
   case WC3C_TEXENV_BLEND:
      o[3] = i ? p[3] * (1.0f - t[3]) + k[3] * t[3] : a ? p[3] * t[3] : p[3];
      break;
   case WC3C_TEXENV_DECAL: o[3] = p[3]; break;
   default: o[3] = a ? p[3] * t[3] : p[3]; break;	/* GL_MODULATE */
   }
}

/*
 * ABI 1.93: a two-sampler program, read by what it computes.
 *
 * Unit 0 is searched over the vendor's fixed environments -- each (mode, base
 * format class) pair its matrix has a distinct triple for -- and, for each,
 * unit 1 over every GL_COMBINE configuration, with GL_PREVIOUS on unit 1 being
 * unit 0's result on the same input vector.  Unit 1's fixed environments are
 * among those configurations (the host oracle checks the fixed triples are
 * COMBINE words), so a two-unit GL_BLEND, ADD, DECAL or REPLACE, a COMBINE on
 * unit 1 beside a fixed unit 0 -- Quake II's overbright lightmap, a detail
 * texture's ADD_SIGNED -- are all one search.  The constants the program reads
 * are the two units' environment colours and, with no colour input, the
 * primary colour st/mesa folded a constant glColor into; every assignment is
 * tried.  A sampler the program never samples -- a unit 1 that replaces
 * whatever unit 0 made -- takes the other unit's coordinate.
 */
static bool
wildcat_vbuf_two_unit_env_program(const struct wildcat_cs *cs,
                                  const struct sp_fragment_shader_variant *fs,
                                  unsigned coord_input[2],
                                  uint32_t env_mode[2],
                                  struct wildcat_two_unit_env *out)
{
   static const struct {
      uint32_t mode, base;
   } unit0[] = {
      { WC3C_TEXENV_MODULATE, WC3C_TEX_BASE_RGBA },
      { WC3C_TEXENV_MODULATE, WC3C_TEX_BASE_RGB },
      { WC3C_TEXENV_MODULATE, WC3C_TEX_BASE_ALPHA },
      { WC3C_TEXENV_REPLACE, WC3C_TEX_BASE_RGBA },
      { WC3C_TEXENV_REPLACE, WC3C_TEX_BASE_RGB },
      { WC3C_TEXENV_REPLACE, WC3C_TEX_BASE_ALPHA },
      { WC3C_TEXENV_ADD, WC3C_TEX_BASE_RGBA },
      { WC3C_TEXENV_ADD, WC3C_TEX_BASE_RGB },
      { WC3C_TEXENV_ADD, WC3C_TEX_BASE_INTENSITY },
      { WC3C_TEXENV_DECAL, WC3C_TEX_BASE_RGBA },
      { WC3C_TEXENV_BLEND, WC3C_TEX_BASE_RGBA },
      { WC3C_TEXENV_BLEND, WC3C_TEX_BASE_RGB },
      { WC3C_TEXENV_BLEND, WC3C_TEX_BASE_INTENSITY },
   };
   struct wc_fs_eval_program *p;
   struct wc_fs_eval_in v[WC_FS_EVAL_VECTORS];
   float tex[WC_FS_EVAL_VECTORS][4], col[WC_FS_EVAL_VECTORS][4];
   float k[WC_FS_EVAL_VECTORS][4], tex1[WC_FS_EVAL_VECTORS][4];
   float k1[WC_FS_EVAL_VECTORS][4], want[WC_FS_EVAL_VECTORS][4];
   struct wc_combine_vals vals[WC_FS_EVAL_VECTORS];
   int slots[3] = { -1, -1, -1 };
   unsigned nslots = 0, nassign = 1;
   bool ok = false;

   if (!fs || !fs->tokens || !cs->texenv_combine_supported)
      return false;
   p = calloc(1, sizeof(*p));
   if (!p)
      return false;
   if (!wc_fs_eval_decode(fs, 3u, p) ||
       (p->coord_input[0] < 0 && p->coord_const[0] < 0 &&
        p->coord_input[1] < 0 && p->coord_const[1] < 0))
      goto out;
   for (unsigned u = 0; u < 2; u++)
      if (p->coord_input[u] < 0 && p->coord_const[u] < 0) {
         p->coord_input[u] = p->coord_input[u ^ 1u];
         p->coord_const[u] = p->coord_const[u ^ 1u];
      }
   for (unsigned s = 0; s < WC_FS_EVAL_CONSTS; s++)
      if (p->const_read & (1u << s)) {
         if (nslots == 3)
            goto out;
         slots[nslots++] = (int)s;
         nassign *= 3u;
      }
   wc_fs_eval_vectors(v, tex, col, k);
   /* A second texel and constant, unrelated to the first: rotate the
    * channels of other vectors' values. */
   for (unsigned i = 0; i < WC_FS_EVAL_VECTORS; i++) {
      const unsigned j = (i + 5u) % WC_FS_EVAL_VECTORS;

      for (unsigned c = 0; c < 4; c++) {
         tex1[i][c] = k[j][(c + 1u) & 3u];
         k1[i][c] = tex[j][(c + 2u) & 3u];
      }
   }
   /* Assignment a, base 3 per slot: the slot is unit 0's colour (0), unit
    * 1's (1) or the folded primary colour (2), each role at most once. */
   for (unsigned a = 0; a < nassign && !ok; a++) {
      int role_slot[3] = { -1, -1, -1 };
      const int *k_slot = role_slot;
      bool clash = false;

      for (unsigned s = 0, rest = a; s < nslots; s++, rest /= 3u) {
         const unsigned role = rest % 3u;

         clash |= role_slot[role] >= 0;
         role_slot[role] = slots[s];
      }
      if (clash || (role_slot[2] >= 0 && p->color_input >= 0))
         continue;
      for (unsigned i = 0; i < WC_FS_EVAL_VECTORS; i++) {
         memcpy(v[i].texel[0], tex[i], sizeof(tex[i]));
         memcpy(v[i].texel[1], tex1[i], sizeof(tex1[i]));
         memcpy(v[i].color, col[i], sizeof(col[i]));
         if (k_slot[0] >= 0)
            memcpy(v[i].konst[k_slot[0]], k[i], sizeof(k[i]));
         if (k_slot[1] >= 0)
            memcpy(v[i].konst[k_slot[1]], k1[i], sizeof(k1[i]));
         if (role_slot[2] >= 0)
            memcpy(v[i].konst[role_slot[2]], col[i], sizeof(col[i]));
         wc_fs_eval_run(p, &v[i], want[i]);
      }
      for (unsigned c0 = 0; c0 < ARRAY_SIZE(unit0) && !ok; c0++) {
         const unsigned sources[4] = {
            WC3C_COMBINE_SRC_TEXTURE1, WC3C_COMBINE_SRC_PREVIOUS,
            WC3C_COMBINE_SRC_PRIMARY, WC3C_COMBINE_SRC_CONSTANT,
         };
         struct wc3c_tex_combine c = {
            .rgb_source = { WC3C_COMBINE_SRC_TEXTURE1,
                            WC3C_COMBINE_SRC_PREVIOUS,
                            WC3C_COMBINE_SRC_CONSTANT },
            .alpha_source = { WC3C_COMBINE_SRC_TEXTURE1,
                              WC3C_COMBINE_SRC_PREVIOUS,
                              WC3C_COMBINE_SRC_CONSTANT },
            .rgb_operand = { WC3C_COMBINE_OP_COLOR, WC3C_COMBINE_OP_COLOR,
                             WC3C_COMBINE_OP_ALPHA },
            .alpha_operand = { WC3C_COMBINE_OP_ALPHA, WC3C_COMBINE_OP_ALPHA,
                               WC3C_COMBINE_OP_ALPHA },
            .rgb_scale = 1, .alpha_scale = 1,
         };
         const uint32_t mode = unit0[c0].mode;

         if ((mode == WC3C_TEXENV_BLEND &&
              (k_slot[0] < 0 || !cs->texenv_color_supported)) ||
             (mode == WC3C_TEXENV_ADD && !cs->texenv_add_supported) ||
             (mode == WC3C_TEXENV_DECAL && !cs->texenv_decal_supported))
            continue;
         for (unsigned i = 0; i < WC_FS_EVAL_VECTORS; i++) {
            wc_texenv_eval(mode, unit0[c0].base, col[i], tex[i], k[i],
                           vals[i].prev);
            memcpy(vals[i].primary, col[i], sizeof(col[i]));
            memcpy(vals[i].konst, k1[i], sizeof(k1[i]));
            memcpy(vals[i].tex, tex1[i], sizeof(tex1[i]));
         }
         if (!wc_combine_search(false, k_slot[1] >= 0 ? 4u : 3u, sources,
                                vals, want, &c))
            continue;
         if (c.rgb_func != WC3C_COMBINE_DOT3_RGBA &&
             !wc_combine_search(true, k_slot[1] >= 0 ? 4u : 3u, sources,
                                vals, want, &c))
            continue;
         env_mode[0] = mode;
         env_mode[1] = WC3C_TEXENV_COMBINE;
         out->base_format[0] = unit0[c0].base;
         out->base_format[1] = WC3C_TEX_BASE_RGBA;
         out->env_color_slot[0] = mode == WC3C_TEXENV_BLEND ? k_slot[0] : -1;
         out->env_color_slot[1] = k_slot[1];
         out->coord_const_slot[0] = p->coord_const[0];
         out->coord_const_slot[1] = p->coord_const[1];
         out->primary_color_slot = role_slot[2];
         out->combine1 = c;
         coord_input[0] = (unsigned)p->coord_input[0];
         coord_input[1] = (unsigned)p->coord_input[1];
         ok = true;
      }
   }
out:
   free(p);
   return ok;
}

static bool
wildcat_vbuf_two_unit_modulate_memo(struct wildcat_vbuf_render *wvr,
                                    const struct sp_fragment_shader_variant *fs,
                                    unsigned coord_input[2], bool base_rgb[2],
                                    uint32_t env_mode[2],
                                    int *rgb_slot, int *alpha_slot,
                                    struct wildcat_two_unit_env *env)
{
   bool hit;
   struct wc_fs_memo *m = wildcat_vbuf_fs_memo(wvr, fs, WC_FS_MEMO_TWO_UNIT,
                                               &hit);

   if (!m)
      return false;
   if (!hit) {
      m->u.two_unit.rgb_slot = -1;
      m->u.two_unit.alpha_slot = -1;
      m->u.two_unit.env_mode[0] = WC3C_TEXENV_MODULATE;
      m->u.two_unit.env_mode[1] = WC3C_TEXENV_MODULATE;
      m->u.two_unit.env.coord_const_slot[0] = -1;
      m->u.two_unit.env.coord_const_slot[1] = -1;
      m->ok = wildcat_vbuf_two_unit_modulate_shader(fs, m->u.two_unit.coord_input,
                                                    m->u.two_unit.base_rgb);
      if (!m->ok &&
          wildcat_vbuf_two_unit_replace_shader(fs, m->u.two_unit.coord_input,
                                               &m->u.two_unit.rgb_slot,
                                               &m->u.two_unit.alpha_slot)) {
         /* The replace form is the RGBA product arm with colour (1,1,1,A). */
         m->u.two_unit.base_rgb[0] = false;
         m->u.two_unit.base_rgb[1] = false;
         m->ok = true;
      }
      if (!m->ok) {
         /* ABI 1.53: the fogged two-unit MODULATE.  The environment is the
          * RGB modulate arm; the fog half is read again by the fog memo. */
         struct wildcat_fog_program fp;

         if (wildcat_vbuf_two_unit_fog_program(fs, &fp)) {
            m->u.two_unit.coord_input[0] = fp.coord_input[0];
            m->u.two_unit.coord_input[1] = fp.coord_input[1];
            m->u.two_unit.base_rgb[0] = fp.base_rgb;
            m->u.two_unit.base_rgb[1] = fp.base_rgb;
            m->ok = true;
         }
      }
      /* ABI 1.68: MODULATE over RGBA or RGB on unit 0, ADD over RGB on
       * unit 1. */
      if (!m->ok && wvr->cs.texenv_add_supported &&
          wildcat_vbuf_two_unit_add_shader(fs, m->u.two_unit.coord_input,
                                           &m->u.two_unit.base_rgb[0])) {
         m->u.two_unit.base_rgb[1] = true;
         m->u.two_unit.env_mode[1] = WC3C_TEXENV_ADD;
         m->ok = true;
      }
      for (unsigned u = 0; m->ok && u < 2; u++) {
         m->u.two_unit.env.base_format[u] = m->u.two_unit.base_rgb[u] ?
            WC3C_TEX_BASE_RGB : WC3C_TEX_BASE_RGBA;
         m->u.two_unit.env.env_color_slot[u] = -1;
      }
      m->u.two_unit.env.primary_color_slot = -1;
      /* ABI 1.93: no shape matched -- read it by what it computes. */
      if (!m->ok && wildcat_texenv_combine_enabled() &&
          wildcat_vbuf_two_unit_env_program(&wvr->cs, fs,
                                            m->u.two_unit.coord_input,
                                            m->u.two_unit.env_mode,
                                            &m->u.two_unit.env)) {
         m->u.two_unit.base_rgb[0] =
            m->u.two_unit.env.base_format[0] == WC3C_TEX_BASE_RGB;
         m->u.two_unit.base_rgb[1] = false;
         m->ok = true;
         wildcat_drops.texenv_two_unit_reads++;
      }
   }
   if (m->ok) {
      coord_input[0] = m->u.two_unit.coord_input[0];
      coord_input[1] = m->u.two_unit.coord_input[1];
      base_rgb[0] = m->u.two_unit.base_rgb[0];
      base_rgb[1] = m->u.two_unit.base_rgb[1];
      env_mode[0] = m->u.two_unit.env_mode[0];
      env_mode[1] = m->u.two_unit.env_mode[1];
      *rgb_slot = m->u.two_unit.rgb_slot;
      *alpha_slot = m->u.two_unit.alpha_slot;
      if (env)
         *env = m->u.two_unit.env;
   }
   return m->ok;
}

/*
 * The replace form's per-draw state condition: the engine's product carries
 * unit 0's sampled alpha, the program discards it, so they agree only when
 * the bound view has no alpha channel.  Checked wherever the recognition is
 * consumed, so the divert decision and the sync stay in step.
 */
static bool
wildcat_vbuf_two_unit_alpha_ok(const struct softpipe_context *sp,
                               int alpha_slot)
{
   const struct pipe_sampler_view *v;

   if (alpha_slot < 0)
      return true;		/* the modulate form has no such condition */
   if (sp->num_sampler_views[MESA_SHADER_FRAGMENT] < 1)
      return false;
   v = sp->sampler_views[MESA_SHADER_FRAGMENT][0];
   return v && !util_format_has_alpha(v->format);
}

static bool
wildcat_vbuf_bitmap_mask_memo(struct wildcat_vbuf_render *wvr,
                              const struct sp_fragment_shader_variant *fs,
                              unsigned texture_unit)
{
   bool hit;
   struct wc_fs_memo *m = wildcat_vbuf_fs_memo(
      wvr, fs, texture_unit ? WC_FS_MEMO_BITMAP1 : WC_FS_MEMO_BITMAP0, &hit);

   if (!m)
      return false;
   if (!hit)
      m->ok = wildcat_vbuf_bitmap_mask_shader(fs, texture_unit);
   return m->ok;
}

/*
 * An UNTEXTURED program is native only as the pass-through the draw path
 * really performs: the fragment colour IS the vertex COLOR varying, or the one
 * constant st/mesa folded glColor into (wildcat_vbuf_flat_color).  That is one
 * MOV of the whole primary colour to the colour output, then END.
 */
static bool
wildcat_vbuf_untextured_passthrough(const struct sp_fragment_shader_variant *fs)
{
   const struct tgsi_shader_info *info;
   struct tgsi_parse_context parse;
   bool match = false;
   int slot;

   if (!fs || !fs->tokens)
      return false;
   info = &fs->info;
   if (info->processor != MESA_SHADER_FRAGMENT ||
       info->num_outputs != 1 ||
       info->output_semantic_name[0] != TGSI_SEMANTIC_COLOR ||
       info->samplers_declared || info->immediate_count ||
       info->uses_kill || info->writes_z ||
       info->num_instructions != 2 ||
       info->opcode_count[TGSI_OPCODE_MOV] != 1 ||
       info->opcode_count[TGSI_OPCODE_END] != 1)
      return false;
   if (tgsi_parse_init(&parse, fs->tokens) != TGSI_PARSE_OK)
      return false;
   while (!tgsi_parse_end_of_tokens(&parse)) {
      const struct tgsi_full_instruction *inst;

      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;
      inst = &parse.FullToken.FullInstruction;
      if (inst->Instruction.Opcode != TGSI_OPCODE_MOV)
         break;
      match = inst->Instruction.NumSrcRegs == 1 &&
              wildcat_tgsi_writes(inst, TGSI_WRITEMASK_XYZW) &&
              wildcat_tgsi_src_xyzw(&inst->Src[0]) &&
              wildcat_tgsi_is_primary(&inst->Src[0], info, &slot);
      /* A constant colour must be the lone vec4 the flat-colour rule
       * recovers; any other slot would come out white. */
      if (match && slot >= 0)
         match = slot == 0 && info->const_file_max[0] == 0 &&
                 !(info->const_buffers_declared & ~1u);
      break;
   }
   tgsi_parse_free(&parse);
   return match;
}

static bool
wildcat_vbuf_untextured_passthrough_memo(struct wildcat_vbuf_render *wvr,
                                         const struct sp_fragment_shader_variant *fs)
{
   bool hit;
   struct wc_fs_memo *m =
      wildcat_vbuf_fs_memo(wvr, fs, WC_FS_MEMO_UNTEXTURED, &hit);

   if (!m)
      return false;
   if (!hit)
      m->ok = wildcat_vbuf_untextured_passthrough(fs);
   return m->ok;
}

static bool
wildcat_vbuf_fog_program_memo(struct wildcat_vbuf_render *wvr,
                              const struct sp_fragment_shader_variant *fs,
                              struct wildcat_fog_program *out,
                              bool textured_fog_supported)
{
   /* textured_fog_supported is a kernel capability, constant for the
    * context's life, so it is not part of the key. */
   bool hit;
   struct wc_fs_memo *m = wildcat_vbuf_fs_memo(wvr, fs, WC_FS_MEMO_FOG, &hit);

   if (!m)
      return false;
   if (!hit)
      m->ok = wildcat_vbuf_fog_program(fs, &m->u.fog, textured_fog_supported);
   if (m->ok)
      *out = m->u.fog;
   return m->ok;
}

/*
 * `base_format_override` when it is non-NULL: it is the program's own answer to
 * "does the texture's alpha participate", which an RGBA8 upload of an RGB texture
 * would otherwise get wrong in the safe direction and a legacy LUMINANCE resource
 * in the unsafe one.  NULL means "derive it from the view", which is what the
 * single-unit path has always done.
 */
/*
 * `allow_mipmap` is false on the two-unit path against a kernel before ABI
 * 1.94, which takes one level per unit there.  Since 1.94 each unit carries its
 * own chain, as the vendor's per-unit texture frames do
 * (wildcat_vbuf_two_unit_mipmap).
 */
/*
 * ABI 1.67: note which rows of level 0 a write map touches, so the next bind
 * re-uploads only those (wildcat_vbuf_tex_update_rows).  Softpipe bumps a
 * resource's timestamp exactly once per write map, when it is unmapped
 * (softpipe_transfer_unmap), so `dirty_generation` is the timestamp the
 * resource has when every write since the upload was one of these.  Any other
 * history -- two maps open at once, a render into the texture, another level,
 * a 3D box -- leaves it unequal, and the next bind uploads the whole map.
 *
 * Why it matters: an update of a few rows used to re-upload the whole padded
 * map.  A compositor texture for an 800x600 window is 1024x1024, so a blinking
 * cursor sent 4 MiB through three copies.
 */
static void
wildcat_vbuf_tex_note_write(struct wildcat_vbuf_render *wvr,
                            struct pipe_resource *res, unsigned level,
                            const struct pipe_box *box)
{
   const unsigned ts = softpipe_resource(res)->timestamp;
   const bool trackable = level == 0 && box && box->z == 0 &&
                          box->depth == 1 && box->height > 0 &&
                          res->target == PIPE_TEXTURE_2D;

   for (unsigned i = 0; i < wildcat_tex_slots(); i++) {
      struct wildcat_tex_entry *e = &wvr->tex_cache[i];

      if (e->res != res)
         continue;
      if (!trackable) {
         e->dirty_generation = 0;
      } else if (e->generation == ts) {
         e->dirty_y0 = (unsigned)box->y;
         e->dirty_y1 = (unsigned)(box->y + box->height);
         e->dirty_x0 = (unsigned)box->x;
         e->dirty_x1 = (unsigned)(box->x + box->width);
         e->dirty_generation = ts + 1;
      } else if (e->dirty_generation == ts) {
         e->dirty_y0 = MIN2(e->dirty_y0, (unsigned)box->y);
         e->dirty_y1 = MAX2(e->dirty_y1, (unsigned)(box->y + box->height));
         e->dirty_x0 = MIN2(e->dirty_x0, (unsigned)box->x);
         e->dirty_x1 = MAX2(e->dirty_x1, (unsigned)(box->x + box->width));
         e->dirty_generation = ts + 1;
      } else {
         e->dirty_generation = 0;
      }
   }
}

/*
 * Are the resource's own bytes exactly the upload's in `format`?  Then a
 * rectangle can go to the kernel straight out of the resource.  RGBA8 needs a
 * texel-preserving swizzle (wildcat_vbuf_swizzle_keeps_texels); a narrower
 * class (ABI 1.92) needs an identity byte gather (wildcat_vbuf_texel_gather),
 * which A8, L8, I8 and L8A8 resources stored as A8, L8, I8 and LA8 have.
 */
static bool
wildcat_vbuf_resource_is_upload(const struct pipe_sampler_view *view,
                                uint32_t format)
{
   const unsigned swizzle[4] = {
      view->swizzle_r, view->swizzle_g, view->swizzle_b, view->swizzle_a,
   };
   uint8_t gather[4];
   unsigned src_bytes;
   bool identity;

   if (format == DRM_WILDCAT_TEX_FORMAT_RGBA8)
      return view->format == PIPE_FORMAT_R8G8B8A8_UNORM &&
             wildcat_vbuf_swizzle_keeps_texels(view->format, swizzle);
   return wildcat_vbuf_texel_gather(view, format, gather, &src_bytes,
                                    &identity) && identity;
}

/*
 * ABI 1.70: load only the RECTANGLE written since the upload -- the columns
 * too, not every whole row they touch.  B.QS's shell layers are 2048 texels
 * wide, so a full-width band re-sent 8 KiB for every row a small damage
 * rectangle touched: 136 updates moved 68.7 MiB in a ten-popup run.
 *
 * And when the resource's bytes already ARE the upload's -- R8G8B8A8 with a
 * texel-preserving swizzle, or a plain one-byte or L8A8 array in its own native
 * class (wildcat_vbuf_resource_is_upload) -- they go to the kernel straight out
 * of the resource, rows `stride` apart: no staging buffer, no copy into it, and no
 * transfer map, whose flush check scans softpipe's whole sampler cache.  That
 * is safe exactly when softpipe is not rendering into the resource, which is
 * what the transfer map's flush exists for, so a bound render target keeps
 * the map.  Any other format is unpacked, for the rectangle only.
 */
static bool
wildcat_vbuf_tex_update_rect(struct wildcat_vbuf_render *wvr,
                             struct wildcat_tex_entry *e,
                             const struct pipe_sampler_view *view,
                             unsigned generation, enum wildcat_tex_mode mode)
{
   struct softpipe_context *sp = wvr->softpipe;
   struct pipe_resource *res = e->res;
   struct softpipe_resource *spr = softpipe_resource(res);
   const struct pipe_framebuffer_state *fb = &sp->framebuffer;
   const unsigned x0 = e->dirty_x0, y0 = e->dirty_y0;
   const unsigned cols = e->dirty_x1 - e->dirty_x0;
   const unsigned rows = e->dirty_y1 - e->dirty_y0;
   const unsigned texel_bytes = wildcat_cs_tex_format_bytes(e->format);
   bool rendered = fb->zsbuf.texture == res;
   bool ok;

   for (unsigned i = 0; i < fb->nr_cbufs; i++)
      rendered |= fb->cbufs[i].texture == res;
   if (wildcat_vbuf_resource_is_upload(view, e->format) && !spr->dt &&
       spr->data && !rendered) {
      const uint8_t *src = (const uint8_t *)spr->data +
                           (size_t)y0 * spr->stride[0] +
                           (size_t)x0 * texel_bytes;

      ok = !wildcat_cs_tex_upload_rect(&wvr->cs, e->address[0], e->width,
                                       e->height, x0, y0, cols, rows,
                                       spr->stride[0], e->format, src);
      if (ok)
         wildcat_drops.tex_rect_direct++;
   } else {
      struct pipe_transfer *xfer = NULL;
      uint8_t *rgba = malloc((size_t)cols * rows * texel_bytes);
      const uint8_t *src;

      if (!rgba)
         return false;
      src = pipe_texture_map(&sp->pipe, res, 0, 0, PIPE_MAP_READ, x0, y0,
                             cols, rows, &xfer);
      if (!src) {
         free(rgba);
         return false;
      }
      ok = wildcat_vbuf_unpack_plane_format(view, src, xfer->stride, cols,
                                            rows, cols, rows, false, false,
                                            false, mode, e->format, rgba);
      pipe_texture_unmap(&sp->pipe, xfer);
      ok = ok && !wildcat_cs_tex_upload_rect(&wvr->cs, e->address[0],
                                             e->width, e->height, x0, y0,
                                             cols, rows, 0, e->format, rgba);
      free(rgba);
   }
   if (!ok)
      return false;
   e->generation = generation;
   e->dirty_generation = 0;
   wildcat_drops.tex_row_updates++;
   wildcat_drops.tex_row_bytes += (uint64_t)cols * rows * texel_bytes;
   return true;
}

/*
 * Bring a resident entry up to date by loading only the rows noted since its
 * upload.  Only for the plain case, where a resource row IS a texture row: one
 * RGBA 2D map with no chain, no mirroring and no power-of-two padding (padding
 * replicates edge texels, so an edge row would move them too).  false leaves
 * the caller to upload the whole map as before.
 */
static bool
wildcat_vbuf_tex_update_rows(struct wildcat_vbuf_render *wvr,
                             struct wildcat_tex_entry *e,
                             const struct pipe_sampler_view *view,
                             unsigned generation, enum wildcat_tex_mode mode)
{
   struct softpipe_context *sp = wvr->softpipe;
   struct pipe_resource *res = e->res;
   struct pipe_transfer *xfer = NULL;
   const unsigned y0 = e->dirty_y0;
   const unsigned rows = e->dirty_y1 - e->dirty_y0;
   const uint8_t *src;
   uint8_t *rgba;
   bool ok;

   if (!wvr->cs.tex_rows_supported || e->dirty_generation != generation ||
       e->dirty_y1 <= e->dirty_y0 || e->dirty_y1 > e->height ||
       e->levels != 1 || e->map_count != 1 ||
       e->target != WC3C_TEX_TARGET_2D || e->mirror_axes ||
       mode != WILDCAT_TEX_MODE_RGBA || view->u.tex.first_level != 0 ||
       res->target != PIPE_TEXTURE_2D ||
       e->width != res->width0 || e->height != res->height0)
      return false;
   if (wvr->cs.tex_rect_supported &&
       e->dirty_x1 > e->dirty_x0 && e->dirty_x1 <= e->width)
      return wildcat_vbuf_tex_update_rect(wvr, e, view, generation, mode);
   rgba = malloc((size_t)e->width * rows *
                 wildcat_cs_tex_format_bytes(e->format));
   if (!rgba)
      return false;
   src = pipe_texture_map(&sp->pipe, res, 0, 0, PIPE_MAP_READ, 0, y0,
                          e->width, rows, &xfer);
   if (!src) {
      free(rgba);
      return false;
   }
   ok = wildcat_vbuf_unpack_plane_format(view, src, xfer->stride, e->width,
                                         rows, e->width, rows, false, false,
                                         false, mode, e->format, rgba);
   pipe_texture_unmap(&sp->pipe, xfer);
   ok = ok && !wildcat_cs_tex_upload_rows(&wvr->cs, e->address[0], e->width,
                                          e->height, y0, rows, e->format,
                                          rgba);
   free(rgba);
   if (!ok)
      return false;
   e->generation = generation;
   e->dirty_generation = 0;
   wildcat_drops.tex_row_updates++;
   wildcat_drops.tex_row_bytes += (uint64_t)e->width * rows *
                                  wildcat_cs_tex_format_bytes(e->format);
   return true;
}

static bool
wildcat_vbuf_sync_texture_unit(struct wildcat_vbuf_render *wvr,
                               unsigned hw_unit, unsigned logical_unit,
                               uint32_t env_mode,
                               const uint32_t *base_format_override,
                               uint32_t env_color, bool allow_mipmap)
{
   struct softpipe_context *sp = wvr->softpipe;
   bool rows_updated;
   struct pipe_sampler_view *view = NULL;
   const struct pipe_sampler_state *samp = NULL;
   struct pipe_resource *res;
   struct pipe_transfer *xfer = NULL;
   struct wildcat_tex_entry *entry;
   const struct util_format_unpack_description *unpack;
   uint32_t wrap_s, wrap_t, wrap_r, min_filter, mag_filter, border_color;
   uint32_t base_format;
   uint32_t target;
   uint8_t *rgba = NULL, *src;
   unsigned level, width, height, depth, logical_w, logical_h, logical_d;
   uint32_t engine_src;
   unsigned pot_w, pot_h, pot_d, pipe_wrap_s, pipe_wrap_t, pipe_wrap_r;
   unsigned generation, map_count, first_layer, mirror_axes;
   unsigned texture_unit = logical_unit;
   size_t plane_bytes, map_bytes, total_bytes;
   size_t level_offset[WC3C_TEX_MAX_LEVELS] = {0};
   unsigned levels = 1;
   float s_scale, t_scale, r_scale, s_bias, t_bias, r_bias;
   float min_lod = 0.0f, max_lod = 0.0f;
   bool converted = true, mirror_s, mirror_t, mirror_r;
   bool texcopy_fallback_flip_y = false;
   enum wildcat_tex_mode mode = WILDCAT_TEX_MODE_RGBA;
   uint32_t texel_format;
   unsigned texel_bytes;

   if (sp->num_sampler_views[MESA_SHADER_FRAGMENT] > texture_unit)
      view = sp->sampler_views[MESA_SHADER_FRAGMENT][texture_unit];
   if (sp->num_samplers[MESA_SHADER_FRAGMENT] > texture_unit)
      samp = sp->samplers[MESA_SHADER_FRAGMENT][texture_unit];
   if (view && view->format == PIPE_FORMAT_R8_UNORM &&
       wildcat_vbuf_bitmap_mask_memo(wvr, sp->fs_variant, texture_unit))
      mode = WILDCAT_TEX_MODE_BITMAP_MASK;
   /* A pure sample-to-output shader consumes the sampler view's already
    * decoded and swizzled RGBA vector, so its hardware equivalent is RGBA
    * REPLACE regardless of the resource's original legacy base format. */
   /*
    * The bitmap path keeps its own answer whatever the program says: it
    * expands an R8 coverage mask into white RGB plus alpha and is deliberately
    * an RGBA MODULATE, and its shader is a six-instruction KILL_IF program the
    * texenv recognizer refuses anyway.  Otherwise a recognized program wins
    * (ABI 1.35), then the legacy "REPLACE consumes the decoded RGBA vector"
    * rule, then the sampler view.
    */
   base_format = mode == WILDCAT_TEX_MODE_BITMAP_MASK ? WC3C_TEX_BASE_RGBA :
                 base_format_override ? *base_format_override :
                 env_mode == WC3C_TEXENV_REPLACE ? WC3C_TEX_BASE_RGBA :
                 view ? wildcat_vbuf_texture_base_format(view->format, mode) :
                        WC3C_TEX_BASE_RGBA;

   if (wildcat_trace_enabled())
      mesa_logw("wildcat: sync_texture hw=%u logical=%u views=%u view=%p "
                "tex=%p enabled=%u target=%u format=%u swizzle=%u%u%u%u "
                "level=%u layer=%u mode=%u env=%u base=%u\n",
                hw_unit, texture_unit,
                sp->num_sampler_views[MESA_SHADER_FRAGMENT],
                (void *)view,
                (void *)(view ? view->texture : NULL),
                wvr->cs.texture.enabled, view ? view->target : 0,
                view ? view->format : 0,
                view ? view->swizzle_r : 0, view ? view->swizzle_g : 0,
                view ? view->swizzle_b : 0, view ? view->swizzle_a : 0,
                view ? view->u.tex.first_level : 0,
                view ? view->u.tex.first_layer : 0, mode, env_mode,
                base_format);
   if (wildcat_trace_enabled() && env_color)
      mesa_logw("wildcat: texture environment colour %08x on hw unit %u\n",
                env_color, hw_unit);

   if (!view || !view->texture || !wvr->cs.texture_supported)
      return false;
   /* Two units are 2D-only in the hardware's vertex mode, and unit 1's bind
    * record carries no cube map: refuse anything else up front rather than
    * discovering it in the emitter, which would fail the whole stream. */
   if (hw_unit && view->target != PIPE_TEXTURE_2D &&
       view->target != PIPE_TEXTURE_RECT && view->target != PIPE_TEXTURE_1D)
      return false;

   res = view->texture;
   level = view->u.tex.first_level;
   width = u_minify(res->width0, level);
   height = u_minify(res->height0, level);
   depth = 1;
   map_count = 1;
   first_layer = view->u.tex.first_layer;

   switch (view->target) {
   case PIPE_TEXTURE_1D:
      target = WC3C_TEX_TARGET_2D;
      height = 1;
      break;
   case PIPE_TEXTURE_2D:
   case PIPE_TEXTURE_RECT:
      target = WC3C_TEX_TARGET_2D;
      break;
   case PIPE_TEXTURE_3D:
      if (!wvr->cs.texture_targets_supported)
         goto unsupported;
      target = WC3C_TEX_TARGET_3D;
      depth = u_minify(res->depth0, level);
      first_layer = 0;
      break;
   case PIPE_TEXTURE_CUBE:
      if (!wvr->cs.texture_targets_supported || width != height ||
          view->u.tex.last_layer - view->u.tex.first_layer + 1u < 6u)
         goto unsupported;
      target = WC3C_TEX_TARGET_CUBE;
      map_count = 6;
      break;
   default:
      goto unsupported;
   }

   unpack = util_format_unpack_description(view->format);
   if (!unpack || (!unpack->unpack_rgba_8unorm &&
                   !unpack->unpack_rgba_8unorm_rect)) {
unsupported:
      wildcat_drops.untextured_draws++;
      if (!wvr->warned_unsupported_tex) {
         mesa_logw("wildcat: sampler view target %u format %u unsupported, "
                   "drawing untextured (further ones are counted, not "
                   "logged)\n", res->target, res->format);
         wvr->warned_unsupported_tex = true;
      }
      return false;
   }

   pipe_wrap_s = samp ? samp->wrap_s : PIPE_TEX_WRAP_REPEAT;
   pipe_wrap_t = samp ? samp->wrap_t : PIPE_TEX_WRAP_REPEAT;
   pipe_wrap_r = samp ? samp->wrap_r : PIPE_TEX_WRAP_REPEAT;
   mirror_s = wildcat_vbuf_wrap_mirrored(pipe_wrap_s);
   mirror_t = view->target != PIPE_TEXTURE_1D &&
      wildcat_vbuf_wrap_mirrored(pipe_wrap_t);
   mirror_r = target == WC3C_TEX_TARGET_3D &&
      wildcat_vbuf_wrap_mirrored(pipe_wrap_r);
   if (target == WC3C_TEX_TARGET_CUBE &&
       (mirror_s || mirror_t || mirror_r))
      goto unsupported;
   wrap_s = wildcat_vbuf_wrap(pipe_wrap_s);
   wrap_t = wildcat_vbuf_wrap(pipe_wrap_t);
   wrap_r = wildcat_vbuf_wrap(pipe_wrap_r);
   /*
    * AN AXIS GL DOES NOT HAVE MUST NOT BE ABLE TO SELECT THE BORDER.
    *
    * A 1D texture is emulated above as a height-1 2D map, so the hardware
    * samples it with whatever t the fragment happens to carry -- but GL ignores
    * t for a 1D texture completely, and an application may leave anything at
    * all in it.  Taking wrap_t from the sampler then lets a t outside [0,1)
    * return the border colour for a texel that can only have come from the one
    * real row.  CLAMP_TO_EDGE selects that row for every t, which is precisely
    * what "ignored" has to mean here.
    *
    * piglit texwrap 1D bordercolor is the proof.  It sets WRAP_T for every
    * target, 1D included (texwrap.c:937), and sweeps t across -1.25 .. 2.25
    * (tt0/tt1, texwrap.c:905-907), so its 1D arm read the border where a texel
    * was expected in all four modes that have a border -- CLAMP_TO_BORDER and
    * MIRROR_CLAMP_TO_BORDER outright, CLAMP and MIRROR_CLAMP as a LINEAR blend
    * containing it -- while the 2D and 3D arms of the same test passed, because
    * there t is a real axis.
    *
    * The r axis of a 2D texture is also ignored.  Unit 1's validated frame
    * requires REPEAT there, so normalize it regardless of the rectangle
    * sampler's unused wrap_r.  st_DrawPixels binds a rectangle sampler with
    * CLAMP_TO_EDGE on all axes; preserving that unused R setting would make
    * the two-unit state block refuse the entire draw.
    */
   if (view->target == PIPE_TEXTURE_1D)
      wrap_t = WC3C_TEXWRAP_CLAMP_TO_EDGE;
   if (wildcat_forced("nowrap")) {
      wrap_s = wrap_t = wrap_r = WC3C_TEXWRAP_CLAMP_TO_EDGE;
      mirror_s = mirror_t = mirror_r = false;
   }
   if (hw_unit == 1 && target == WC3C_TEX_TARGET_2D)
      wrap_r = WC3C_TEXWRAP_REPEAT;
   mirror_axes = (mirror_s ? 1u : 0u) | (mirror_t ? 2u : 0u) |
                 (mirror_r ? 4u : 0u);
   min_filter = (samp && samp->min_img_filter == PIPE_TEX_FILTER_LINEAR) ?
      WC3C_TEXFILTER_LINEAR : WC3C_TEXFILTER_NEAREST;
   /*
    * The mipmap min-filters, in the vendor table's order: index 2 + (GL enum &
    * 3), i.e. NEAREST_MIPMAP_NEAREST, LINEAR_MIPMAP_NEAREST,
    * NEAREST_MIPMAP_LINEAR, LINEAR_MIPMAP_LINEAR.  Gallium splits GL's single
    * enum into an image filter and a mip filter, so recombine them the same way
    * round: the mip filter is the outer choice.
    *
    * Only promoted once a chain is actually resident, below -- selecting a
    * mipmap filter with one level loaded is precisely the "sample levels that
    * were never loaded" hazard the old comment in wildcat_3d_client.h warned
    * about.
    */
   mag_filter = (samp && samp->mag_img_filter == PIPE_TEX_FILTER_LINEAR) ?
      WC3C_TEXFILTER_LINEAR : WC3C_TEXFILTER_NEAREST;
   border_color = wildcat_vbuf_border_color(view, samp);
   if (mode == WILDCAT_TEX_MODE_BITMAP_MASK)
      border_color = 0x00ffffff;

   /*
    * The sampler's configuration register carries only log2 of each extent,
    * so a non-power-of-two image cannot be described to it.  Upload it into
    * the next power of two instead and scale the texcoords to match: the
    * ordinary images occupy the top-left corner.  A mirrored axis prepends a
    * reflected copy, so MIRRORED_REPEAT becomes REPEAT and the mirror-clamp
    * family becomes the matching ordinary clamp mode after an affine
    * coordinate scale/bias.  Remaining padding is edge-replicated so a LINEAR
    * tap exactly on the last texel does not blend in gaps.
    */
   logical_w = width * (mirror_s ? 2u : 1u);
   logical_h = height * (mirror_t ? 2u : 1u);
   logical_d = depth * (mirror_r ? 2u : 1u);
   pot_w = util_next_power_of_two(logical_w);
   pot_h = util_next_power_of_two(logical_h);
   pot_d = util_next_power_of_two(logical_d);
   /* Cube direction coordinates cannot be rescaled independently without
    * changing face selection, so only the core square/POT form is native. */
   if (target == WC3C_TEX_TARGET_CUBE &&
       (pot_w != width || pot_h != height))
      goto unsupported;
   generation = softpipe_resource(res)->timestamp;

   /*
    * Is this resource one the engine can fill from -- another process's render
    * target?  Asked HERE, before the lookup, because the answer is this
    * entry's identity: a compositor imports the client's dma-buf as a new
    * EGLImage every commit, so the pipe_resource differs every frame while the
    * memory behind it is the same recycled buffer.  See
    * wildcat_tex_entry::src_gem.
    *
    * The conditions are the engine-copy path's own, below: a copy fills one
    * level of one map, and produces neither a mirrored nor a bitmap-mask
    * texture.
    */
   engine_src = (wvr->cs.stable_texcopy_supported &&
                 target == WC3C_TEX_TARGET_2D &&
                 map_count == 1u && mirror_axes == 0u &&
                 mode == WILDCAT_TEX_MODE_RGBA && level == 0u) ?
      wildcat_vbuf_resource_gem_handle(wvr, res) : 0u;

   /*
    * ABI 1.66: the producer keeps a snapshot of this buffer -- a texture that
    * holds exactly the frame it committed, in the orientation TEXCOPY writes
    * -- and BIND lets this file sample it.  No copy, no map, and nothing to
    * race: the producer refills it only after this file has released the
    * buffer.  Without one (ENOENT), or before its first frame (ENODATA), fall
    * through to TEXCOPY and the CPU exactly as before.
    */
   if (engine_src && wvr->cs.snapshot_supported) {
      uint32_t addresses[6] = {0}, snap_w, snap_h;

      if (wildcat_vbuf_snapshot_lookup(wvr, engine_src, &addresses[0],
                                       &snap_w, &snap_h) &&
          snap_w >= width && snap_h >= height) {
         wildcat_cs_bind_texture(&wvr->cs, hw_unit, WC3C_TEX_TARGET_2D,
                                 addresses, snap_w, snap_h, 1u,
                                 min_filter, mag_filter, wrap_s, wrap_t,
                                 wrap_r, border_color, env_mode, base_format,
                                 env_color);
         /* Snapshot/TEXCOPY rows are bottom-up, while the imported resource's
          * row zero is top-first. Normalize that internal storage here so a
          * compositor can use the buffer's declared orientation unchanged. */
         wvr->tex_s_scale[hw_unit] =
            (view->target == PIPE_TEXTURE_RECT ? 1.0f : (float)width) /
            (float)snap_w;
         wvr->tex_t_scale[hw_unit] =
            -(view->target == PIPE_TEXTURE_RECT ? 1.0f : (float)height) /
            (float)snap_h;
         wvr->tex_r_scale[hw_unit] = 1.0f;
         wvr->tex_s_bias[hw_unit] = 0.0f;
         wvr->tex_t_bias[hw_unit] = (float)height / (float)snap_h;
         wvr->tex_r_bias[hw_unit] = 0.0f;
         if (!hw_unit)
            wvr->bitmap_mask = false;
         wildcat_drops.snapshot_binds++;
         return true;
      }
   }

   entry = wildcat_vbuf_tex_find(wvr, view, mirror_axes, mode, engine_src);
   /*
    * An engine-filled entry is never an ordinary hit: softpipe's timestamp
    * cannot see a write another PROCESS made to the shared buffer, so a
    * resident one would keep showing the frame it was filled with -- the
    * compositor would display a still picture of a running game.  It is
    * reused only for the rest of the frame that filled it, from this very
    * import (wildcat_tex_entry::shared_frame).  A fill that fell back to the
    * CPU is keyed on the resource rather than the GEM handle, so look for
    * that one too.  Otherwise fall through and re-copy; the allocation is
    * reused, which is the whole point of finding the entry.
    */
   if (engine_src && !wildcat_vbuf_tex_shared_current(wvr, entry, view,
                                                      generation))
      entry = wildcat_vbuf_tex_find(wvr, view, mirror_axes, mode, 0u);
   /* Only some rows changed since the upload: load just those, and the entry
    * is then as current as a hit. */
   rows_updated = entry && !engine_src && entry->generation != generation &&
                  wildcat_vbuf_tex_update_rows(wvr, entry, view, generation,
                                               mode);
   if (entry && (engine_src ?
                 wildcat_vbuf_tex_shared_current(wvr, entry, view,
                                                 generation) :
                 entry->generation == generation)) {
      /*
       * Resident and unchanged: no map, no swizzle, no ioctl.  The allocation
       * geometry has to be re-published because a disable transition zeroes it,
       * and a configuration word built from zeros declares a 1x1 texture -- the
       * proven silent trap where every fragment samples texel (0,0).
       */
      entry->last_use = ++wvr->tex_clock;
      /* Without a chain the filter must not be promoted either. */
      if (allow_mipmap)
         min_filter = wildcat_vbuf_mip_filter(entry, samp, min_filter,
                                              &min_lod, &max_lod);
      wildcat_cs_bind_texture(&wvr->cs, hw_unit, entry->target, entry->address,
                              entry->width, entry->height, entry->depth,
                              min_filter, mag_filter, wrap_s, wrap_t, wrap_r,
                              border_color, env_mode, base_format, env_color);
      wildcat_cs_bind_texture_format(&wvr->cs, hw_unit, entry->format);
      if (allow_mipmap && entry->levels > 1u)
         wildcat_cs_bind_texture_levels(&wvr->cs, hw_unit, entry->levels,
                                        entry->level_address, min_lod, max_lod);
      if (wildcat_vbuf_lod_bias(wvr) && samp)
         wildcat_cs_bind_texture_lod_bias(&wvr->cs, hw_unit, samp->lod_bias);
      wvr->tex_s_scale[hw_unit] = entry->s_scale;
      wvr->tex_t_scale[hw_unit] = entry->t_scale;
      wvr->tex_r_scale[hw_unit] = entry->r_scale;
      wvr->tex_s_bias[hw_unit] = entry->s_bias;
      wvr->tex_t_bias[hw_unit] = entry->t_bias;
      wvr->tex_r_bias[hw_unit] = entry->r_bias;
      if (!hw_unit)
         wvr->bitmap_mask = mode == WILDCAT_TEX_MODE_BITMAP_MASK;
      if (engine_src)
         wildcat_drops.tex_shared_reuses++;
      else if (!rows_updated)
         wildcat_drops.tex_hits++;
      return true;
   }

   /* Refuse before doing the CPU work, not after: an oversize texture cannot
    * become resident whatever we pad and swizzle. */
   if (!wildcat_cs_tex_uploadable(&wvr->cs,
         target == WC3C_TEX_TARGET_3D ? WC3C_TEX_TARGET_3D :
                                       WC3C_TEX_TARGET_2D,
         pot_w, pot_h, target == WC3C_TEX_TARGET_3D ? pot_d : 1)) {
      wildcat_drops.untextured_oversize++;
      if (!wvr->warned_unsupported_tex) {
         mesa_logw("wildcat: cannot upload a %ux%ux%u texture (padded to "
                   "%ux%ux%u; at most %u bytes per map), drawing untextured "
                   "(further ones are counted, not logged)\n",
                   width, height, depth, pot_w, pot_h, pot_d,
                   wvr->cs.max_texture_bytes);
         wvr->warned_unsupported_tex = true;
      }
      return false;
   }

   /*
    * The engine path, before any CPU work: when this resource is another
    * process's render target -- a compositor sampling a client -- the pixels are
    * already in VRAM and the engine can move them into texture memory itself,
    * doing the split-across-two-Cougars to mirrored transform in silicon.
    *
    * The alternative below maps the producer's buffer, converts every pixel and
    * repacks it to a power of two, once per frame. Measured on a 1024x768
    * client that was 88% of the compositor's CPU and held it to 10.2 fps.
    *
    * Whether this resource qualifies was decided above, with the cache lookup,
    * because the answer is the entry's identity.  ENOENT from the copy simply
    * means the buffer is ordinary memory, so fall through.
    */
   {
      const uint32_t src = engine_src;

      if (src && wildcat_trace_enabled())
         mesa_logw("wildcat: engine-copy candidate %ux%u bind %#x -> gem %u\n",
                   width, height, res->bind, src);
      if (src) {
         struct wildcat_tex_entry *copied = wildcat_vbuf_tex_upload(
            wvr, view, generation, target, pot_w, pot_h, 1u, 1u,
            mirror_axes, mode, DRM_WILDCAT_TEX_FORMAT_RGBA8, NULL, src,
            width, height, 1u, NULL,
            (view->target == PIPE_TEXTURE_RECT ? 1.0f : (float)width) /
               (float)pot_w,
            -(view->target == PIPE_TEXTURE_RECT ? 1.0f : (float)height) /
               (float)pot_h,
            1.0f, 0.0f, (float)height / (float)pot_h, 0.0f);
         const int copy_errno = copied ? 0 : errno;

         if (!copied && wildcat_trace_enabled())
            mesa_logw("wildcat: engine copy from gem %u declined: %s\n",
                      src, strerror(copy_errno));
         if (copied) {
            wildcat_cs_bind_texture(&wvr->cs, hw_unit, copied->target,
                                    copied->address, copied->width,
                                    copied->height, copied->depth,
                                    min_filter, mag_filter, wrap_s, wrap_t,
                                    wrap_r, border_color, env_mode,
                                    base_format, env_color);
            wvr->tex_s_scale[hw_unit] = copied->s_scale;
            wvr->tex_t_scale[hw_unit] = copied->t_scale;
            wvr->tex_r_scale[hw_unit] = copied->r_scale;
            wvr->tex_s_bias[hw_unit] = copied->s_bias;
            wvr->tex_t_bias[hw_unit] = copied->t_bias;
            wvr->tex_r_bias[hw_unit] = copied->r_bias;
            if (!hw_unit)
               wvr->bitmap_mask = false;
            copied->shared_frame = wvr->frame_serial;
            wildcat_drops.tex_engine_copies++;
            return true;
         }
         /*
          * E2BIG (a texture wider than 1024 texels, which the kernel no longer
          * copies into) comes only after the object was found to name a target,
          * so its staged buffer is a target's frame exactly as for EBUSY.
          *
          * EBUSY is ABI 1.64's precise signal that this GEM is a live render
          * target but its completed-frame token was consumed or invalidated by
          * the producer starting the next frame.  Its shared buffer still holds
          * the stable top-first snapshot.  Flip that snapshot while uploading
          * it so it has the same bottom-up orientation as successful TEXCOPY.
          * ENOENT identifies ordinary memory and must retain its declared row
          * order.
          */
         texcopy_fallback_flip_y = copy_errno == EBUSY ||
                                   copy_errno == E2BIG;
         if (texcopy_fallback_flip_y && wildcat_trace_enabled())
            mesa_logw("wildcat: using row-flipped stable snapshot for gem %u\n",
                      src);
      }
   }

   /*
    * ABI 1.92: store it in the narrowest native format that samples the same
    * (wildcat_vbuf_texel_format); every buffer size and offset below is in
    * that format's texels.  A resource the engine may fill (engine_src)
    * stays RGBA8: TEXCOPY writes RGBA8 and finds the same entry.
    */
   texel_format = engine_src ? DRM_WILDCAT_TEX_FORMAT_RGBA8 :
                  wildcat_vbuf_texel_format(wvr, view, mode);
   texel_bytes = wildcat_cs_tex_format_bytes(texel_format);
   plane_bytes = (size_t)pot_w * pot_h * texel_bytes;
   map_bytes = plane_bytes * (target == WC3C_TEX_TARGET_3D ? pot_d : 1u);
   total_bytes = map_bytes * map_count;

   /*
    * The mip chain shares one buffer with level 0: levels 1..N are appended
    * after the maps, each at its own offset, because wildcat_vbuf_tex_upload
    * wants a single base pointer and one DMA per level anyway.  level_offset[0]
    * stays 0, which is where level 0 already lives.
    */
   /*
    * The chain is uploaded whenever the sampler wants one, whichever path
    * asks first: `allow_mipmap` decides what a BIND names (below), not what
    * is resident.  Gating the upload on it made the entry's level count depend
    * on which draw created it, and the two-unit bind then found an 8-level
    * chain under a texture a one-unit draw had uploaded -- a 48-word frame
    * the kernel refuses (Quake III's whole multitextured world).
    */
   levels = wildcat_vbuf_mip_levels(view, samp, target, width, height,
                                    depth, pot_w, pot_h, pot_d, mode,
                                    wildcat_vbuf_mipmap_3d(wvr));
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: mip decision: levels=%u (mip_filter=%d img=%d "
                "view levels %u..%u, %ux%u padded %ux%u, target=%u mode=%u)\n",
                levels, samp ? (int)samp->min_mip_filter : -1,
                samp ? (int)samp->min_img_filter : -1,
                view->u.tex.first_level, view->u.tex.last_level,
                width, height, pot_w, pot_h, target, mode);
   if (wildcat_trace_enabled() && samp)
      mesa_logw("wildcat: sampler lods: min=%.3f max=%.3f bias=%.3f\n",
                samp->min_lod, samp->max_lod, samp->lod_bias);
   for (unsigned l = 1; l < levels; l++) {
      level_offset[l] = total_bytes;
      total_bytes += (size_t)wildcat_mip_extent(pot_w, l) *
                     wildcat_mip_extent(pot_h, l) *
                     (target == WC3C_TEX_TARGET_3D ?
                         wildcat_mip_extent(pot_d, l) : 1u) * texel_bytes;
   }

   rgba = malloc(total_bytes);
   if (!rgba)
      converted = false;

   if (rgba && target == WC3C_TEX_TARGET_3D) {
      const unsigned normal_z = mirror_r ? depth : 0;

      src = pipe_texture_map_3d(&sp->pipe, res, level, PIPE_MAP_READ,
                                0, 0, 0, width, height, depth, &xfer);
      if (!src) {
         converted = false;
      } else {
         for (unsigned z = 0; z < depth && converted; z++)
            converted = wildcat_vbuf_unpack_plane_format(
               view, src + (size_t)z * xfer->layer_stride, xfer->stride,
               width, height, pot_w, pot_h, mirror_s, mirror_t, false,
               mode, texel_format,
               rgba + (size_t)(normal_z + z) * plane_bytes);
         pipe_texture_unmap(&sp->pipe, xfer);
         xfer = NULL;
         if (mirror_r)
            for (unsigned z = 0; z < depth && converted; z++)
               memcpy(rgba + (size_t)z * plane_bytes,
                      rgba + (size_t)(normal_z + depth - 1u - z) *
                         plane_bytes,
                      plane_bytes);
         for (unsigned z = logical_d; z < pot_d && converted; z++)
            memcpy(rgba + (size_t)z * plane_bytes,
                   rgba + (size_t)(logical_d - 1u) * plane_bytes,
                   plane_bytes);
      }
      /* ABI 1.95: levels 1..N of a 3D chain, plane by plane, truncating
       * the chain where one cannot be read (see the 2D loop below).  A
       * chain is unpadded, so no mirror or padding applies. */
      for (unsigned l = 1; l < levels && converted; l++) {
         const unsigned lw = wildcat_mip_extent(width, l);
         const unsigned lh = wildcat_mip_extent(height, l);
         const unsigned ld = wildcat_mip_extent(depth, l);
         const size_t lplane = (size_t)lw * lh * texel_bytes;
         bool level_ok = true;

         src = pipe_texture_map_3d(&sp->pipe, res, level + l, PIPE_MAP_READ,
                                   0, 0, 0, lw, lh, ld, &xfer);
         if (!src) {
            levels = l;
            break;
         }
         for (unsigned z = 0; z < ld && level_ok; z++)
            level_ok = wildcat_vbuf_unpack_plane_format(
               view, src + (size_t)z * xfer->layer_stride, xfer->stride,
               lw, lh, lw, lh, false, false, false, mode, texel_format,
               rgba + level_offset[l] + (size_t)z * lplane);
         pipe_texture_unmap(&sp->pipe, xfer);
         xfer = NULL;
         if (!level_ok)
            levels = l;
      }
   } else if (rgba) {
      for (unsigned map = 0; map < map_count && converted; map++) {
         src = pipe_texture_map(&sp->pipe, res, level, first_layer + map,
                                PIPE_MAP_READ, 0, 0, width, height, &xfer);
         if (!src) {
            converted = false;
            break;
         }
         converted = wildcat_vbuf_unpack_plane_format(
            view, src, xfer->stride, width, height, pot_w, pot_h,
            mirror_s, mirror_t, texcopy_fallback_flip_y, mode,
            texel_format, rgba + (size_t)map * map_bytes);
         pipe_texture_unmap(&sp->pipe, xfer);
         xfer = NULL;
      }

      /*
       * Levels 1..N, each from its own resource level.  The chain is relative to
       * the view: level L here is resource level first_level + L, which is what
       * makes GL_TEXTURE_BASE_LEVEL work without touching the configuration word
       * -- the view's first level IS this texture's level 0 as far as the
       * sampler is concerned.
       *
       * A level that cannot be mapped truncates the chain rather than failing
       * the texture; the chain stays contiguous from 0, so a shorter one is
       * still a valid chain, just with a higher minimum LOD.
       */
      for (unsigned l = 1; l < levels && converted; l++) {
         const unsigned lw = wildcat_mip_extent(width, l);
         const unsigned lh = wildcat_mip_extent(height, l);

         src = pipe_texture_map(&sp->pipe, res, level + l, first_layer,
                                PIPE_MAP_READ, 0, 0, lw, lh, &xfer);
         if (!src) {
            levels = l;
            break;
         }
         if (!wildcat_vbuf_unpack_plane_format(view, src, xfer->stride, lw,
                                               lh, lw, lh, mirror_s, mirror_t,
                                               texcopy_fallback_flip_y, mode,
                                               texel_format,
                                               rgba + level_offset[l]))
            levels = l;
         pipe_texture_unmap(&sp->pipe, xfer);
         xfer = NULL;
      }
   }

   /* RECT coordinates arrive in texels.  Cube direction coordinates are never
    * scaled; every other normalized target is scaled onto its padded volume. */
   s_scale = view->target == PIPE_TEXTURE_RECT ? 1.0f / (float)pot_w :
             target == WC3C_TEX_TARGET_CUBE ? 1.0f :
             (float)width / (float)pot_w;
   t_scale = view->target == PIPE_TEXTURE_RECT ? 1.0f / (float)pot_h :
             target == WC3C_TEX_TARGET_CUBE ? 1.0f :
             (float)height / (float)pot_h;
   r_scale = target == WC3C_TEX_TARGET_3D ?
      (float)depth / (float)pot_d : 1.0f;
   s_bias = mirror_s ? (float)width / (float)pot_w : 0.0f;
   t_bias = mirror_t ? (float)height / (float)pot_h : 0.0f;
   r_bias = mirror_r ? (float)depth / (float)pot_d : 0.0f;
   if (texcopy_fallback_flip_y) {
      /* This upload deliberately matches TEXCOPY's bottom-up storage. Match
       * its coordinate transform too; ordinary CPU uploads stay top-first. */
      t_scale = -t_scale;
      t_bias = (float)height / (float)pot_h;
   }

   if (converted && texel_format != DRM_WILDCAT_TEX_FORMAT_RGBA8) {
      wildcat_drops.tex_class_uploads++;
      wildcat_drops.tex_class_format_uploads[texel_format & 7u]++;
      wildcat_drops.tex_class_rgba8_bytes += total_bytes / texel_bytes * 4u;
      wildcat_drops.tex_class_bytes += total_bytes;
   }
   wildcat_drops.tex_uploads++;
   wildcat_drops.tex_upload_bytes += total_bytes;
   int64_t upload_t0 = os_time_get_nano();
   entry = converted ? wildcat_vbuf_tex_upload(
      wvr, view, generation, target, pot_w, pot_h, pot_d, map_count,
      mirror_axes, mode, texel_format, rgba, 0u, 0u, 0u, levels,
      level_offset, s_scale, t_scale, r_scale, s_bias, t_bias,
      r_bias) : NULL;
   wildcat_drops.tex_upload_ns += os_time_get_nano() - upload_t0;
   free(rgba);

   if (!entry) {
      wildcat_drops.tex_resident_failures++;
      if (!wvr->warned_unsupported_tex) {
         mesa_logw("wildcat: could not make a target %u format %u "
                   "%ux%ux%u texture resident (padded to %ux%ux%u): %s -- "
                   "drawing untextured (further ones are counted, not "
                   "logged)\n", view->target, view->format, width, height,
                   depth, pot_w, pot_h, pot_d,
                   converted ? strerror(errno) : "map/format/allocation");
         wvr->warned_unsupported_tex = true;
      }
      return false;
   }
   /* The engine declined, so these texels are the CPU's copy of the shared
    * buffer; they serve the rest of this frame like an engine fill would. */
   if (engine_src)
      entry->shared_frame = wvr->frame_serial;
   if (allow_mipmap)
      min_filter = wildcat_vbuf_mip_filter(entry, samp, min_filter,
                                           &min_lod, &max_lod);
   wildcat_cs_bind_texture(&wvr->cs, hw_unit, entry->target, entry->address,
                           entry->width, entry->height, entry->depth,
                           min_filter, mag_filter, wrap_s, wrap_t, wrap_r,
                           border_color, env_mode, base_format, env_color);
   wildcat_cs_bind_texture_format(&wvr->cs, hw_unit, entry->format);
   if (allow_mipmap && entry->levels > 1u)
      wildcat_cs_bind_texture_levels(&wvr->cs, hw_unit, entry->levels,
                                     entry->level_address, min_lod, max_lod);
   if (wildcat_vbuf_lod_bias(wvr) && samp)
      wildcat_cs_bind_texture_lod_bias(&wvr->cs, hw_unit, samp->lod_bias);
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: mip bound: entry levels=%u min_filter=%u lod %.2f..%.2f "
                "addr0=%08x addr1=%08x addr2=%08x\n",
                entry->levels, min_filter, min_lod, max_lod, entry->address[0],
                entry->levels > 1 ? entry->level_address[1] : 0,
                entry->levels > 2 ? entry->level_address[2] : 0);
   wvr->tex_s_scale[hw_unit] = s_scale;
   wvr->tex_t_scale[hw_unit] = t_scale;
   wvr->tex_r_scale[hw_unit] = r_scale;
   wvr->tex_s_bias[hw_unit] = s_bias;
   wvr->tex_t_bias[hw_unit] = t_bias;
   wvr->tex_r_bias[hw_unit] = r_bias;
   if (!hw_unit)
      wvr->bitmap_mask = mode == WILDCAT_TEX_MODE_BITMAP_MASK;
   return true;
}

/*
 * Decide which logical samplers this draw uses, and publish each on its own
 * hardware unit.
 *
 * THE SHADER, NOT THE BOUND VIEWS, SAYS WHETHER TEXTURING IS ON:
 * glDisable(GL_TEXTURE_2D) leaves the sampler view bound (Gallium permits stale
 * bindings the shader never samples), so a view-keyed decision kept the unit
 * sampling on untextured draws -- observed on hardware as yellow*cyan
 * (00/ff/00) on the teardown gate.  The fixed-function fragment program declares
 * exactly the enabled logical units, so its declared-samplers mask is the
 * authority.  The upload cache is deliberately kept across a disable: the
 * allocation is still resident and a later re-enable must not re-upload it.
 *
 * A lone sampler 0 or sampler 1 is lowered onto hardware unit 0 as one closed
 * state/coordinate pair, which keeps the byte-identical single-unit stream
 * whichever logical unit the state tracker named.  Mask 0x3 is the two-unit
 * path, but ONLY for the exact recognized GL_MODULATE program and only for
 * triangle lists -- the hardware's four-coordinate layout exists on no other
 * primitive, and there is no way to know any other two-sampler program's
 * environment.
 */
/*
 * Is this draw's fragment program a texture environment the native backend
 * cannot express?
 *
 * wildcat_vbuf_sync_texture() lowers a lone sampler 0 or 1 onto hardware unit 0,
 * and recognizes exactly the two-unit GL_MODULATE programs the state tracker
 * emits.  Anything else used to call wildcat_cs_disable_texture() and draw the
 * primitive UNTEXTURED, which is not a slow path but a WRONG one: the texture
 * simply vanishes from the equation.
 *
 * `draw-pixel-with-texture` is that bug in one probe.  st/mesa compiles
 * glDrawPixels-while-texturing into two samplers, the app's texture sampled at a
 * CONSTANT coordinate (the current glTexCoord, in a constant buffer) modulating
 * the pixel rectangle:
 *
 *   0: MOV TEMP[0], CONST[0][0].xyxw
 *   1: TXP TEMP[0], TEMP[0], SAMP[0], 2D
 *   2: TEX TEMP[1], IN[0].xyyy, SAMP[1], 2D
 *   3: MUL OUT[0], TEMP[0], TEMP[1]
 *
 * That is not the recognized two-unit shape (one input, a constant buffer, five
 * instructions), so the whole modulation was dropped and the test read white
 * where it asked for 0.2,0,0.
 *
 * So divert instead, exactly as logicop does.  This IS the sticky-ownership
 * hazard -- the surface becomes software-owned and every later draw against it
 * follows -- which is why it is deliberately scoped to the case that was
 * previously drawn wrong, and no wider: a lone sampler still takes the hardware
 * path, and the recognized two-unit programs (which is what Quake III emits) are
 * not diverted at all.  Correct pixels on the CPU beat wrong pixels on the
 * hardware; the counter says when it happens.
 *
 * The recognizer's own preconditions are part of the question, so this asks it
 * the same way sync_texture() does, with the same primitive.
 */
/*
 * WILDCAT_DUMP_FS at the point of rejection: each distinct program once.  Once
 * per sampler mask would show only the first of the several programs one
 * client can reject -- Team Arena rejects more than one two-unit shape.
 */
static void
wildcat_vbuf_dump_rejected_fs(const struct sp_fragment_shader_variant *fs,
                              unsigned mask)
{
   static const void *dumped[64];
   static unsigned num_dumped;

   if (!fs || !fs->tokens || !debug_get_bool_option("WILDCAT_DUMP_FS", false))
      return;
   for (unsigned i = 0; i < num_dumped; i++)
      if (dumped[i] == fs)
         return;
   if (num_dumped == ARRAY_SIZE(dumped))
      return;
   dumped[num_dumped++] = fs;
   mesa_logw("wildcat: DIVERTED fragment program, samplers_declared=%#x, "
             "%u inputs, %u instructions:\n", mask, fs->info.num_inputs,
             fs->info.num_instructions);
   tgsi_dump(fs->tokens, 0);
}

/*
 * The interpolating GL_DECAL program is taken only over an RGBA view: GL
 * defines GL_DECAL over RGB and RGBA alone, the RGB case arrives as the
 * GL_REPLACE RGB program instead, and the vendor's arm has words for nothing
 * else.  Over any other base format the program diverts.
 */
/*
 * A unit with no texcoord varying is sent s = t = 0 (q = 1) by both vertex
 * paths, so a coordinate st/mesa folded into a constant is drawn natively only
 * while that constant samples there too.  It is read per draw: the constant
 * changes without the program changing.
 */
static bool
wildcat_vbuf_texenv_coord_ok(const struct softpipe_context *sp,
                             const struct wildcat_texenv_program *prog)
{
   const struct tgsi_exec_consts_info *ci =
      &sp->mapped_constants[MESA_SHADER_FRAGMENT][0];
   const float *c;

   if (prog->coord_const_slot < 0)
      return true;
   if (!ci->ptr ||
       ci->size < (unsigned)(prog->coord_const_slot + 1) * 4 * sizeof(float))
      return false;
   c = (const float *)ci->ptr + prog->coord_const_slot * 4;
   return c[0] == 0.0f && c[1] == 0.0f && c[3] != 0.0f;
}

/* A folded two-unit coordinate is supplied as the packer's constant s/t
 * when the draw module has no varying for that hardware unit.  Limit this
 * path to q=1, which covers glTexCoord2f and agrees for TEX and TXP. */
static bool
wildcat_vbuf_two_unit_coord(const struct softpipe_context *sp,
                            int slot, float *s, float *t)
{
   const struct tgsi_exec_consts_info *ci =
      &sp->mapped_constants[MESA_SHADER_FRAGMENT][0];
   const float *c;

   if (slot < 0) {
      *s = *t = 0.0f;
      return true;
   }
   if (!ci->ptr || ci->size < (unsigned)(slot + 1) * 4 * sizeof(float))
      return false;
   c = (const float *)ci->ptr + slot * 4;
   if (!isfinite(c[0]) || !isfinite(c[1]) || c[3] != 1.0f)
      return false;
   *s = c[0];
   *t = c[1];
   return true;
}

static bool
wildcat_vbuf_two_unit_coords_ok(const struct softpipe_context *sp,
                                const struct wildcat_two_unit_env *env)
{
   float s, t;

   return wildcat_vbuf_two_unit_coord(sp, env->coord_const_slot[0], &s, &t) &&
          wildcat_vbuf_two_unit_coord(sp, env->coord_const_slot[1], &s, &t);
}

static bool
wildcat_vbuf_decal_view_ok(struct softpipe_context *sp, unsigned unit)
{
   const struct pipe_sampler_view *view =
      sp->num_sampler_views[MESA_SHADER_FRAGMENT] > unit ?
         sp->sampler_views[MESA_SHADER_FRAGMENT][unit] : NULL;
   uint32_t base;

   if (!view)
      return false;
   base = wildcat_vbuf_texture_base_format(view->format, WILDCAT_TEX_MODE_RGBA);
   return base == WC3C_TEX_BASE_RGBA;
}

static bool
wildcat_vbuf_fs_texture_unexpressible(struct softpipe_context *sp,
                                      struct wildcat_vbuf_render *wvr,
                                      enum mesa_prim prim)
{
   unsigned coord_input[2] = { 0, 0 };
   bool base_format_rgb[2] = { false, false };
   uint32_t env_mode[2];
   int two_unit_rgb_slot = -1, two_unit_alpha_slot = -1;
   struct wildcat_two_unit_env two_unit_env;
   unsigned mask;

   if (!sp->fs_variant)
      return false;
   mask = sp->fs_variant->info.samplers_declared;
   if (!mask) {
      /*
       * UNTEXTURED, and native only as a pass-through
       * (wildcat_vbuf_untextured_passthrough).  Anything that computes -- a
       * GL_COMBINE whose sources are only the primary colour and
       * GL_CONSTANT, say -- used to be drawn as the pass-through, or white
       * when no colour could be named: silently wrong, and hidden while the
       * ownership latch kept every draw after an earlier divert on the CPU
       * (ext_texture_env_combine-combine).  Fog tails and the
       * separate-specular sum keep their own gates, and WILDCAT_TEXENV=0
       * keeps the old fall-through as the reference arm.
       */
      if (!wildcat_texenv_enabled() || wildcat_vbuf_fs_uses_fog(sp) ||
          wildcat_vbuf_fs_uses_second_color(sp) ||
          wildcat_vbuf_untextured_passthrough_memo(wvr, sp->fs_variant))
         return false;
      wildcat_vbuf_dump_rejected_fs(sp->fs_variant, 0);
      return true;
   }
   if (mask == 1u || mask == 2u) {
      /*
       * ONE unit used to be unconditionally "expressible", and an
       * unrecognized environment then silently became GL_MODULATE in
       * wildcat_vbuf_sync_texture() -- which is exactly how GL_ADD,
       * GL_DECAL and every GL_COMBINE rendered wrong without a single
       * divert being counted: gl-1.3-texture-env's ADD/DECAL subtests and
       * all of texture-env-combine failed natively with `texture-program=0`
       * (docs/11-textures.md section 11.10).  An environment
       * the recognizer has not read now DIVERTS -- correct-and-slow, the
       * same discipline as every other unexpressible program -- and is
       * counted by the texture-program counter at the call site.
       *
       * Carve-outs, each owned elsewhere: a fog-tailed program belongs to
       * the fog gate (fog_ok runs the recognized shapes natively and
       * soft_fog diverts the rest -- deciding it here would divert fogged
       * GL_MODULATE draws the fog matcher serves); the glBitmap mask shape
       * has its own recognizer and texture mode; WILDCAT_TEXENV=0 keeps
       * the pre-ABI-1.35 fall-through as the A/B reference arm it always
       * was.
       */
      if (!wildcat_texenv_enabled())
         return false;
      /* All three recognitions are per-variant memoised, so the common case
       * (a read shape, seen before) costs a pointer-keyed lookup and no
       * parse at all.  The carve-out checks run only for the programs that
       * fail recognition, which the fog and bitmap shapes always do. */
      {
         struct wildcat_texenv_program gate_prog;

         if (wildcat_vbuf_texenv_program_memo(wvr, sp->fs_variant, mask == 2u,
                                              &gate_prog) &&
             (!gate_prog.base_format_from_view ||
              wildcat_vbuf_decal_view_ok(sp, mask == 2u)) &&
             wildcat_vbuf_texenv_coord_ok(sp, &gate_prog))
            return false;
      }
      if (wildcat_vbuf_fs_uses_fog(sp))
         return false;
      if (wildcat_vbuf_bitmap_mask_memo(wvr, sp->fs_variant, mask == 2u))
         return false;
      /* Rejected: this branch used to return before any dump. */
      wildcat_vbuf_dump_rejected_fs(sp->fs_variant, mask);
      return true;
   }
   if (mask == 3u && prim == MESA_PRIM_TRIANGLES &&
       wvr->cs.two_unit_supported &&
       wildcat_vbuf_two_unit_modulate_memo(wvr, sp->fs_variant, coord_input,
                                           base_format_rgb, env_mode,
                                           &two_unit_rgb_slot,
                                           &two_unit_alpha_slot,
                                           &two_unit_env) &&
       wildcat_vbuf_two_unit_alpha_ok(sp, two_unit_alpha_slot) &&
       wildcat_vbuf_two_unit_coords_ok(sp, &two_unit_env))
      return false;		/* a recognized two-unit form */
   /*
    * The C5 divert fires HERE, before sync_texture's WILDCAT_DUMP_FS branch
    * can ever see the program -- which hid Quake II's rejected two-unit
    * shape behind 913 counted diverts and zero dumps.  Dump the
    * rejected program at the point of rejection instead.
    */
   wildcat_vbuf_dump_rejected_fs(sp->fs_variant, mask);
   return true;
}

static void
wildcat_vbuf_sync_texture(struct wildcat_vbuf_render *wvr,
                          enum mesa_prim prim)
{
   struct softpipe_context *sp = wvr->softpipe;
   struct wildcat_texenv_program texenv;
   unsigned mask, coord_input[2] = { 0, 0 };
   uint32_t env_mode, base_format = WC3C_TEX_BASE_RGBA, env_color = 0;
   bool two_units, texenv_ok = false;
   bool base_format_rgb[2] = { false, false };
   uint32_t unit_env_mode[2] = { WC3C_TEXENV_MODULATE, WC3C_TEXENV_MODULATE };
   int two_unit_rgb_slot = -1, two_unit_alpha_slot = -1;
   struct wildcat_two_unit_env two_unit_env;

   wvr->bitmap_mask = false;
   wvr->texture_units = 0;
   wvr->texture_unit[0] = 0;
   wvr->texture_unit[1] = 1;
   wvr->texenv_primary_slot = -1;
   wvr->texenv_separate_specular = false;
   wvr->two_unit_rgb_slot = -1;
   wvr->two_unit_alpha_slot = -1;

   mask = sp->fs_variant ? sp->fs_variant->info.samplers_declared : 0;
   two_units = mask == 3 &&
               prim == MESA_PRIM_TRIANGLES &&
               wvr->cs.two_unit_supported &&
               wildcat_vbuf_two_unit_modulate_memo(wvr, sp->fs_variant,
                                                   coord_input,
                                                   base_format_rgb,
                                                   unit_env_mode,
                                                   &two_unit_rgb_slot,
                                                   &two_unit_alpha_slot,
                                                   &two_unit_env) &&
               wildcat_vbuf_two_unit_alpha_ok(sp, two_unit_alpha_slot) &&
               wildcat_vbuf_two_unit_coords_ok(sp, &two_unit_env);
   if (!sp->fs_variant || (mask != 1 && mask != 2 && !two_units)) {
      /*
       * WILDCAT_DUMP_FS dumps any fragment program this driver cannot express,
       * once per distinct sampler mask.  Gallium has no fixed-function texture
       * environment -- the GL state tracker compiles glTexEnv into the shader --
       * so the ONLY way to know a two-unit GL_MODULATE from any other
       * two-sampler program is to recognize the exact tokens the state tracker
       * emits, and they cannot be guessed.  This is how to obtain them: run the
       * app with WILDCAT_DUMP_FS=1 and read the TGSI back.
       *
       * The condition is "could not express", not "unknown mask": a mask 3
       * program that the recognizer REJECTS is exactly the case that needs its
       * tokens read, and gating on the mask alone hid it.
       */
      if (mask && sp->fs_variant && sp->fs_variant->tokens &&
          debug_get_bool_option("WILDCAT_DUMP_FS", false)) {
         static unsigned dumped_masks;

         if (mask < 32 && !(dumped_masks & (1u << mask))) {
            dumped_masks |= 1u << mask;
            mesa_logw("wildcat: UNHANDLED fragment program, samplers_declared="
                      "%#x, %u inputs, %u instructions:\n", mask,
                      sp->fs_variant->info.num_inputs,
                      sp->fs_variant->info.num_instructions);
            tgsi_dump(sp->fs_variant->tokens, 0);
         }
      }
      if (mask)
         wildcat_drops.untextured_draws++;
      wildcat_cs_disable_texture(&wvr->cs);
      return;
   }

   if (two_units) {
      uint32_t unit_base_format[2] = {
         two_unit_env.base_format[0], two_unit_env.base_format[1],
      };
      uint32_t unit_env_color[2] = { 0u, 0u };

      /*
       * Each unit's environment and base format are what the recognizer just
       * read from the program -- both GL_MODULATE except in the ABI 1.68
       * MODULATE x ADD form -- not what the resources suggest.  The
       * coordinate varyings are resolved by the recognized inputs' semantics,
       * not assumed.
       */
      for (unsigned u = 0; u < 2; u++) {
         unsigned in = coord_input[u];
         const struct tgsi_shader_info *info = &sp->fs_variant->info;

         if (two_unit_env.coord_const_slot[u] >= 0) {
            wvr->texture_unit[u] = u;
            wvr->coord_index[u] = UINT_MAX;
            continue;
         }

         if (in >= info->num_inputs ||
             (info->input_semantic_name[in] != TGSI_SEMANTIC_TEXCOORD &&
              info->input_semantic_name[in] != TGSI_SEMANTIC_GENERIC)) {
            wildcat_drops.untextured_draws++;
            wildcat_cs_disable_texture(&wvr->cs);
            return;
         }
         wvr->texture_unit[u] = u;
         wvr->coord_index[u] = info->input_semantic_index[in];
      }
      /* ABI 1.93: each unit's GL_TEXTURE_ENV_COLOR, and unit 1's combiner
       * when the program was read by what it computes. */
      for (unsigned u = 0; u < 2; u++)
         if (two_unit_env.env_color_slot[u] >= 0 &&
             !wildcat_vbuf_texenv_color(wvr, two_unit_env.env_color_slot[u],
                                        &unit_env_color[u])) {
            wildcat_drops.untextured_draws++;
            wildcat_cs_disable_texture(&wvr->cs);
            return;
         }
      if (unit_env_mode[1] == WC3C_TEXENV_COMBINE)
         wildcat_cs_set_texenv_combine(&wvr->cs, 1, &two_unit_env.combine1);
      /* The folded glColor, which wildcat_vbuf_flat_color supplies as the
       * vertex colour. */
      wvr->texenv_primary_slot = two_unit_env.primary_color_slot;
      if (!wildcat_vbuf_sync_texture_unit(wvr, 0, wvr->texture_unit[0],
                                          unit_env_mode[0],
                                          &unit_base_format[0],
                                          unit_env_color[0],
                                          wildcat_vbuf_two_unit_mipmap(wvr)) ||
          !wildcat_vbuf_sync_texture_unit(wvr, 1, wvr->texture_unit[1],
                                          unit_env_mode[1],
                                          &unit_base_format[1],
                                          unit_env_color[1],
                                          wildcat_vbuf_two_unit_mipmap(wvr))) {
         /* One good unit is not this program: fall back to untextured rather
          * than paint half the equation. */
         wildcat_drops.untextured_draws++;
         wildcat_cs_disable_texture(&wvr->cs);
         return;
      }
      if (wvr->cs.texture.levels > 1u || wvr->cs.texture1.levels > 1u)
         wildcat_drops.two_unit_mip_draws++;
      for (unsigned u = 0; u < 2; u++)
         if (two_unit_env.coord_const_slot[u] >= 0) {
            float s, t;

            /* The gate read these same constants before vertex_info. */
            if (!wildcat_vbuf_two_unit_coord(sp,
                    two_unit_env.coord_const_slot[u], &s, &t)) {
               wildcat_cs_disable_texture(&wvr->cs);
               return;
            }
            wvr->tex_s_bias[u] += s * wvr->tex_s_scale[u];
            wvr->tex_t_bias[u] += t * wvr->tex_t_scale[u];
         }
      wvr->texture_units = 2;
      /* The replace form's colour is the CONSTANT (C.rgb or white, C.w);
       * the pack loop and the vbuf flat colour both read these slots. */
      wvr->two_unit_rgb_slot = two_unit_rgb_slot;
      wvr->two_unit_alpha_slot = two_unit_alpha_slot;
      return;
   }

   /*
    * ONE unit, so unit 1 has to be taken down explicitly.  cs->texture1 is
    * sticky -- it is state, not a per-draw argument -- so a draw that follows a
    * two-unit one and merely binds unit 0 would keep emitting a two-unit block
    * with unit 1 still pointing at whatever it sampled last.  Observed exactly
    * that way: glnativemultitex's one-unit frame produced a two-unit stream.
    */
   wildcat_cs_disable_texture_unit(&wvr->cs, 1);
   wvr->texture_unit[0] = mask == 2;
   wvr->coord_index[0] = wvr->texture_unit[0];
   /*
    * ABI 1.35.  Read the whole environment out of the tokens: the mode, the
    * base format the state tracker compiled against, GL_TEXTURE_ENV_COLOR, and
    * the constant slot holding the primary colour when st/mesa folded
    * glColor4f into one (which wildcat_vbuf_flat_color then recovers -- the
    * lone-vec4 rule cannot, because a GL_BLEND program declares two).
    *
    * An unrecognized program keeps exactly what this driver did before the
    * recognizer existed: GL_MODULATE with the base format derived from the
    * sampler view.  Since the C5 divert gate
    * (wildcat_vbuf_fs_texture_unexpressible), the only programs that still
    * reach that fall-through are the carve-outs -- fog-tailed programs
    * (whose GL_MODULATE the fog matcher enforced), the glBitmap mask, and
    * the WILDCAT_TEXENV=0 reference arm probe/glwctexenv A/Bs against;
    * every other unrecognized environment diverts before getting here.
    */
   texenv_ok = wildcat_vbuf_texenv_program_memo(wvr, sp->fs_variant,
                                                wvr->texture_unit[0], &texenv);
   /*
    * The reference arm keeps only the recognition this driver had before ABI
    * 1.35 -- the plain sample-to-output GL_REPLACE, which is exactly
    * (REPLACE, RGBA) here -- so WILDCAT_TEXENV=0 is the old behaviour rather
    * than merely "no recognizer".
    */
   if (texenv_ok && !wildcat_texenv_enabled() &&
       !(texenv.env_mode == WC3C_TEXENV_REPLACE &&
         texenv.base_format == WC3C_TEX_BASE_RGBA))
      texenv_ok = false;
   /* GL_BLEND needs the kernel to accept a non-zero environment colour and the
    * three combine triples that read it; against an older one, decline the
    * recognition rather than emit a submission it will refuse. */
   if (texenv_ok && texenv.env_mode == WC3C_TEXENV_BLEND &&
       !wvr->cs.texenv_color_supported)
      texenv_ok = false;
   if (texenv_ok) {
      env_mode = texenv.env_mode;
      base_format = texenv.base_format;
      if (env_mode == WC3C_TEXENV_COMBINE)
         wildcat_cs_set_texenv_combine(&wvr->cs, 0, &texenv.combine);
      wvr->texenv_primary_slot = texenv.primary_color_slot;
      wvr->texenv_separate_specular = texenv.separate_specular;
      if (texenv.env_color_slot >= 0 &&
          !wildcat_vbuf_texenv_color(wvr, texenv.env_color_slot, &env_color))
         texenv_ok = false;
   }
   if (!texenv_ok)
      env_mode = WC3C_TEXENV_MODULATE;
   /*
    * A fog-tailed program carries its environment inside the fog matcher's
    * shape, which enforced GL_MODULATE.  Its RGB arm (the product masked to
    * .xyz, the alpha from the primary colour) names the base format exactly
    * as the unfogged reader's MODULATE RGB/L arm does, so it takes the same
    * (GL_MODULATE, RGB) pair rather than the base the sampler view suggests.
    */
   const bool fog_base_rgb = !texenv_ok && wvr->fog_ok &&
                             !wvr->fog_prog.two_unit && wvr->fog_prog.base_rgb;

   if (fog_base_rgb)
      base_format = WC3C_TEX_BASE_RGB;
   /*
    * The single-unit dump, and why it is not the same as the UNHANDLED one.
    *
    * A lone sampler is always "expressible", so it never reaches that dump --
    * and yet the environment still has to be RECOGNIZED: an unrecognized
    * program would silently become GL_MODULATE.  Reading the tokens is the
    * only way to add a mode (Gallium has no fixed-function texture
    * environment), so this is how the shapes above were obtained, GL_ADD and
    * GL_DECAL last: WILDCAT_DUMP_FS=1 with a client that sets the mode --
    * probe/glwctexenv `dump` drives them all.  Keyed on the shader VARIANT, not on the
    * instruction count: several of the shapes are the same length, and a
    * length key hid four of them on the first run.
    */
   if (sp->fs_variant->tokens &&
       debug_get_bool_option("WILDCAT_DUMP_FS", false)) {
      static const char *const modes[] = { "GL_MODULATE", "GL_REPLACE",
                                           "GL_BLEND", "GL_ADD", "GL_DECAL",
                                           "GL_COMBINE" };
      static const void *dumped[32];
      static unsigned ndumped;
      unsigned i;

      for (i = 0; i < ndumped; i++)
         if (dumped[i] == (const void *)sp->fs_variant)
            break;
      if (i == ndumped && ndumped < ARRAY_SIZE(dumped)) {
         dumped[ndumped++] = (const void *)sp->fs_variant;
         mesa_logw("wildcat: SINGLE-SAMPLER fragment program, taken as %s over "
                   "base format %u (%srecognized), samplers_declared=%#x, %u "
                   "inputs, %u instructions, %u immediates, %u const "
                   "buffers:\n",
                   modes[env_mode < ARRAY_SIZE(modes) ? env_mode : 0],
                   texenv_ok ? base_format : 0u, texenv_ok ? "" : "NOT ",
                   mask, sp->fs_variant->info.num_inputs,
                   sp->fs_variant->info.num_instructions,
                   sp->fs_variant->info.immediate_count,
                   sp->fs_variant->info.const_buffers_declared);
         tgsi_dump(sp->fs_variant->tokens, 0);
      }
   }
   if (!wildcat_vbuf_sync_texture_unit(wvr, 0, wvr->texture_unit[0], env_mode,
                                       (texenv_ok && !texenv.base_format_from_view) ||
                                       fog_base_rgb ? &base_format : NULL,
                                       env_color, true)) {
      wildcat_cs_disable_texture(&wvr->cs);
      return;
   }
   wvr->texture_units = 1;
}

static void
wildcat_vbuf_draw_elements(struct vbuf_render *vbr,
                           const uint16_t *indices, unsigned nr_indices)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_render(vbr);
   struct wildcat_vbuf_map map;
   unsigned target_width, target_height;
   float inv_map_width, inv_map_height, y_bias;
   bool flip_y;
   struct wc3c_fragment_state fragment;
   struct wc3c_primitive_raster_state primitive = {0};
   const struct pipe_rasterizer_state *rast = wvr->softpipe->rasterizer;
   unsigned quantum, max_chunk;
   unsigned emitted = 0;

   if (wvr->bounds_only) {
      for (unsigned i = 0; i < nr_indices; i++) {
         const float *v = (const float *)(
            (const uint8_t *)wvr->vertex_buffer +
            (size_t)indices[i] * wvr->vertex_size);

         /* A NaN compares false both ways and is simply not counted. */
         for (unsigned c = 0; c < 2; c++) {
            if (v[c] < wvr->bounds_min[c])
               wvr->bounds_min[c] = v[c];
            if (v[c] > wvr->bounds_max[c])
               wvr->bounds_max[c] = v[c];
         }
      }
      wvr->bounds_hit |= nr_indices != 0;
      return;
   }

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

   switch (wvr->prim) {
   case MESA_PRIM_TRIANGLES:
      primitive.primitive = WC3C_PRIMITIVE_TRIANGLES;
      quantum = 3;
      max_chunk = WC3C_MAX_PRIM_TRI_VERTICES;
      break;
   case MESA_PRIM_POINTS:
      primitive.primitive = WC3C_PRIMITIVE_POINTS;
      quantum = 1;
      max_chunk = WC3C_MAX_PRIM_VERTICES;
      break;
   case MESA_PRIM_LINES:
      primitive.primitive = WC3C_PRIMITIVE_LINES;
      quantum = 2;
      max_chunk = WC3C_MAX_PRIM_TRI_VERTICES;
      break;
   default:
      wildcat_drops.drops_prim++;
      if (!wvr->warned_unsupported_prim) {
         wvr->warned_unsupported_prim = true;
         mesa_logw("wildcat: dropping a %s batch; only point, independent "
                   "line and triangle lists are emitted\n",
                   u_prim_name(wvr->prim));
      }
      return;
   }
   if (primitive.primitive != WC3C_PRIMITIVE_TRIANGLES &&
       !wvr->cs.points_lines_supported) {
      wildcat_drops.drops_prim++;
      if (!wvr->warned_unsupported_prim) {
         wvr->warned_unsupported_prim = true;
         mesa_logw("wildcat: dropping a %s batch; the kernel lacks "
                   "FEATURE_POINTS_LINES\n", u_prim_name(wvr->prim));
      }
      return;
   }
   if (nr_indices < quantum)
      return;
   nr_indices -= nr_indices % quantum;

   primitive.point_size = rast ? rast->point_size : 1.0f;
   primitive.line_width = rast ? rast->line_width : 1.0f;
   primitive.flatshade = rast && rast->flatshade;
   primitive.point_smooth = rast && rast->point_smooth;
   primitive.line_smooth = rast && rast->line_smooth;
   /* While draw's stipple stage is in the pipeline it has already cut the
    * primitive into its phase-correct on-runs, and Cougar stipple on top would
    * corrupt both the repeat factor and the strip/loop phase.  Independent
    * GL_LINES run without the stage (wildcat_line_stipple_hw_enabled) and get
    * the Cougar's.  Gallium stores factor - 1. */
   primitive.line_stipple = rast && rast->line_stipple_enable &&
      !wvr->softpipe->draw->pipeline.line_stipple;
   if (primitive.line_stipple) {
      wildcat_drops.lines_stipple_hw++;
      primitive.line_stipple_factor = rast->line_stipple_factor + 1u;
      primitive.line_stipple_pattern = rast->line_stipple_pattern;
   } else {
      primitive.line_stipple_factor = 1u;
      primitive.line_stipple_pattern = 0xffffu;
   }
   wildcat_cs_set_primitive_raster(&wvr->cs, &primitive);

   if (!wildcat_vbuf_target(wvr, &map))
      return;

   target_width = map.target_width;
   target_height = map.target_height;
   inv_map_width = 1.0f / (float)map.map_width;
   inv_map_height = 1.0f / (float)map.map_height;
   y_bias = (float)map.y_off;
   /* A negative viewport y scale is st/mesa saying the framebuffer's row 0 is
    * the top of the display; see the file comment. */
   flip_y = wvr->softpipe->draw->viewports[0].scale[1] < 0.0f;
   wvr->last_flip_y = flip_y;
   if (!wildcat_vbuf_msaa_control(wvr))
      return;
   if (!wildcat_vbuf_fragment_state(wvr, &fragment))
      return;
   if (!wildcat_vbuf_scissor(wvr, &fragment, &map, flip_y, NULL))
      return;

   /* st passes glPolygonOffset through 1:1 (offset_units = OffsetUnits,
    * offset_scale = OffsetFactor, offset_tri = OffsetFill); the emitter owns
    * the hardware conversion.  A kernel without the feature simply renders
    * without offset -- the draw itself must not be dropped for it. */
   wildcat_cs_set_polygon_offset(
      &wvr->cs, rast && primitive.primitive == WC3C_PRIMITIVE_TRIANGLES &&
                   rast->offset_tri,
      rast ? rast->offset_scale : 0.0f,
      rast ? rast->offset_units : 0.0f);

   /* ABI 1.33.  Armed straight from the GL state, the way
    * __C3ValidateRasterizationRegisters arms it -- the register is the polygon
    * raster mode, so it is inert for points and lines.  Only reachable with the
    * draw module's own stipple stage unhooked; otherwise wildcat_draw_vbo would
    * have diverted this draw. */
   wildcat_cs_set_polygon_stipple(
      &wvr->cs, wvr->poly_stipple_hw && rast && rast->poly_stipple_enable,
      wvr->poly_stipple);
   wildcat_cs_set_polygon_smooth(&wvr->cs,
      rast && primitive.primitive == WC3C_PRIMITIVE_TRIANGLES &&
      rast->poly_smooth);

   /*
    * The draw module already transformed, clipped, culled and viewport-mapped
    * these vertices, so the geometry engine must do none of it.  Both are
    * sticky in the command stream, and a hardware-T&L draw may have set them,
    * so restore them here rather than assume.
    */
   wildcat_cs_set_transform(&wvr->cs, NULL);
   /*
    * And no modelview either (ABI 1.32).  There is no eye space on this path at
    * all: the draw module has already transformed these vertices, so a
    * modelview here would have the engine derive the fog coordinate from a
    * clip-space position.  wildcat_vbuf_fragment_state drops fog when this is
    * clear, which is what keeps the stream's fog/modelview pairing valid.
    */
   wildcat_cs_set_modelview(&wvr->cs, NULL);
   /*
    * And no lighting: the draw module has already LIT these vertices, so the
    * engine must not light them again.  Without this, a lit draw that falls
    * back right after native lit draws inherits their lighting state and the
    * whole submission re-lights (or, for a complex form, is refused at
    * begin) -- latent since ABI 1.44, first exercised when the ABI 1.48 arms
    * joined glwclight's default run.
    */
   wildcat_cs_set_lighting(&wvr->cs, NULL);
   /* And no texgen, for the same reason: the draw module has already
    * generated these coordinates (ABI 1.50). */
   wildcat_cs_set_texgen(&wvr->cs, 0, NULL, NULL);
   /* And no n-gon class: this path emits decomposed triangles (ABI 1.51). */
   wildcat_cs_set_ngon(&wvr->cs, 0);
   /* And no user clip planes: the draw module has clipped these primitives
    * already, and the clip routine (0x24) takes triangles only, so a plane
    * set left by a clipped hardware-T&L draw would refuse a point or line
    * batch at begin (glwcclip's `after` arm). */
   wildcat_cs_set_clip(&wvr->cs, 0, NULL);
   wildcat_cs_set_cull(&wvr->cs, false, false, true);
   /* ABI 1.79: a triangle batch whose one 2D unit has some q != 1 sends the
    * projective (s, t, r, q) for the rasterizer to divide per fragment; see
    * wildcat_vbuf_rcp_q for why the per-vertex divide is only exact when q is
    * constant across a primitive. */
   wildcat_cs_set_projective(&wvr->cs,
      primitive.primitive == WC3C_PRIMITIVE_TRIANGLES &&
      wildcat_vbuf_batch_projective(wvr, indices, nr_indices));

   if (wildcat_cs_begin(&wvr->cs, target_width, target_height,
                        &fragment)) {
      /* The draw module has already reduced this draw as far as it can;
       * a refused state is lost here, so it is counted where it can be
       * seen. */
      if (wvr->cs.begin_refused)
         wildcat_drops.begin_refused++;
      return;
   }

   while (emitted < nr_indices) {
      unsigned chunk = MIN2(nr_indices - emitted, max_chunk);

      if (!wildcat_cs_room_for(&wvr->cs, chunk)) {
         /* Close this submission and start another; state is re-emitted. */
         if (wildcat_cs_submit(&wvr->cs))
            return;
         wildcat_vbuf_mark_native_outputs(wvr);
         if (wildcat_cs_begin(&wvr->cs, target_width, target_height,
                              &fragment))
            return;
         continue;
      }

      const unsigned stride =
         wildcat_vbuf_hw_stride(wvr, wvr->cs.rgba_vertices);
      uint32_t *packed = wildcat_cs_primitive_payload(&wvr->cs, chunk);

      if (!packed)
         return;

      int64_t pack_t0 = os_time_get_nano();
      for (unsigned i = 0; i < chunk; i++) {
         wildcat_vbuf_pack_vertex(wvr, indices[emitted + i], inv_map_width,
                                  inv_map_height, y_bias, flip_y,
                                  wvr->cs.rgba_vertices,
                                  &packed[i * stride]);
      }

      /*
       * The draw flatshade stage preserves the provoking vertex while it
       * decomposes strips, fans and quads, but it does not make the other
       * packed colours constant for this vbuf backend.  Tomcat's flat clip
       * function is still selected above; duplicate the provoking colour as
       * well so every independent primitive is correct even on the unclipped
       * fast path where that function does not rewrite vertex attributes.
       */
      if (rast && rast->flatshade && quantum > 1) {
         const unsigned color = wildcat_vbuf_texcoord_count(wvr);
         const unsigned color_words = wvr->cs.rgba_vertices ? 4 : 3;
         const unsigned provoking = rast->flatshade_first ? 0 : quantum - 1;

         for (unsigned first = 0; first < chunk; first += quantum) {
            const uint32_t *src =
               &packed[(first + provoking) * stride + color];

            for (unsigned vertex = 0; vertex < quantum; vertex++)
               memcpy(&packed[(first + vertex) * stride + color], src,
                      color_words * sizeof(*src));
         }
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
         /* Packed layout: [s,t[,p]] then R,G,B[,A] then x,y,z. */
         const unsigned tex = wildcat_vbuf_texcoord_count(wvr);
         const unsigned pos = stride - 3;

         for (unsigned i = 0; i < chunk; i++) {
            const uint32_t *v = &packed[i * stride];
            float x = wildcat_packed_float(&v[pos]);
            float y = wildcat_packed_float(&v[pos + 1]);
            float z = wildcat_packed_float(&v[pos + 2]);

            xmin = MIN2(xmin, x); xmax = MAX2(xmax, x);
            ymin = MIN2(ymin, y); ymax = MAX2(ymax, y);
            zmin = MIN2(zmin, z); zmax = MAX2(zmax, z);
            if (tex) {
               float s = wildcat_packed_float(&v[0]);
               float t = wildcat_packed_float(&v[1]);

               smin = MIN2(smin, s); smax = MAX2(smax, s);
               tmin = MIN2(tmin, t); tmax = MAX2(tmax, t);
            }
         }
         mesa_logw("wildcat: frame %u batch %u: %u verts x[%.3f %.3f] "
                   "y[%.3f %.3f] z[%.9g %.9g] rgb[%.2f %.2f %.2f] a=%.2f tex=%d %ux%u@%#x "
                   "s[%.3f %.3f] t[%.3f %.3f] blend=%d %d/%d func=%d "
                   "atest=%d/%d depth=%d/%d/%d\n",
                   wildcat_drops.frames, wildcat_drops.draws_submitted, chunk,
                   xmin, xmax, ymin, ymax, zmin, zmax,
                   wildcat_packed_float(&packed[tex]),
                   wildcat_packed_float(&packed[tex + 1]),
                   wildcat_packed_float(&packed[tex + 2]),
                   wvr->cs.rgba_vertices ?
                      wildcat_packed_float(&packed[tex + 3]) : 1.0f,
                   wvr->cs.texture.enabled, wvr->cs.texture.width,
                   wvr->cs.texture.height, wvr->cs.texture.address,
                   smin, smax, tmin, tmax,
                   fragment.blend, fragment.src_rgb, fragment.dst_rgb,
                   fragment.blend_func, fragment.alpha_test,
                   fragment.alpha_func, fragment.depth_test,
                   fragment.depth_write, fragment.depth_func);
      }
      if (wildcat_cs_commit_primitive_payload(&wvr->cs, chunk))
         return;
      wildcat_drops.draws_submitted++;
      emitted += chunk;
   }

   {
      int64_t t0 = os_time_get_nano();
      int ret;

      ret = wildcat_cs_submit(&wvr->cs);
      wildcat_drops.draw_ns += os_time_get_nano() - t0;
      if (!ret)
         wildcat_vbuf_mark_native_outputs(wvr);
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

/* ========================================================== hardware T&L ==
 *
 * pipe_context::draw_vbo, taking the transform off the CPU.
 *
 * Everything above this line goes through the draw module, which runs the
 * vertex shader in the TGSI bytecode interpreter -- 27.6% of an ioquake3 frame
 * (profiled) -- clips, culls, divides and viewport
 * maps, and hands us window coordinates we convert back to NDC.  The geometry
 * engine does all of that in hardware and has done all along; the driver simply
 * fed it an identity matrix.  What is now proved on hardware:
 *
 *   - execution function 0x10 applies the 0x1d000010 matrix, row-major for a
 *     column vector, and the hardware performs the perspective divide
 *     (tests/probe/wc3dmvp.c);
 *   - the cull packets plus execution function 0x1a implement GL backface
 *     culling with GL's own winding convention, and the geometry engine clips
 *     against the near plane exactly where GL says -- a triangle with one vertex
 *     behind the eye came back PIXEL-IDENTICAL to the CPU-clipped reference
 *     (tests/probe/wc3dcull.c).
 *
 * The remaining problem is a Gallium one: the driver is handed an opaque TGSI
 * vertex shader, not a matrix.  So we RECOVER the matrix by running the shader
 * on a basis of probe vertices and then VERIFY the result on further probe
 * vertices.  If the shader is affine in exactly one input -- which every
 * fixed-function GL 1.x transform is -- the recovery is exact and the
 * verification proves it; if it is not, the verification fails and the draw goes
 * back through the draw module unchanged.  Nothing here assumes a particular
 * instruction selection, constant-buffer layout or Mesa version.
 *
 * WILDCAT_HWTL=0 disables the whole path, which is what makes an A/B a single
 * build.
 */

/* Where one attribute lives in the vertex buffers. */
struct wc_hwtl_attr {
   const uint8_t *base;
   unsigned stride;
   enum pipe_format format;
   /* Set once per draw: every element of this array is 4-byte aligned, so the
    * float formats can be read with plain loads instead of memcpy.  sparc64
    * traps on an unaligned load, so this must be proved, not assumed. */
   bool aligned;
   /* Highest vertex index whose whole element is inside the buffer.  A user
    * buffer has no declared size -- softpipe hands the draw module ~0 for one
    * too -- so it stays UINT_MAX and the caller is no less careful than the
    * software path. */
   unsigned max_index;
   /* Mesa's own decoder for a format the switch in wc_hwtl_fetch does not
    * list (wc_hwtl_generic_fetch); NULL for the listed ones. */
   util_format_fetch_rgba_func_ptr fetch;
};

static void *(*wildcat_orig_create_vs_state)(struct pipe_context *,
                                             const struct pipe_shader_state *);
static void (*wildcat_orig_delete_vs_state)(struct pipe_context *, void *);

/*
 * ABI 1.50: the texgen NIR shape reader.
 *
 * ffvertex_prog.c builds the sphere / normal-map / reflection texgen
 * arithmetic with no state slot of its own (build_sphere_texgen /
 * build_reflect_texgen / get_transformed_normal), so unlike the lighting
 * reader this one has to recognize INSTRUCTIONS: the exact DAG st hands the
 * driver ("NIR before handing off to driver", captured on host softpipe
 * the shape is driver-independent).  The pieces, with %names
 * from that dump:
 *
 *   n'    = vec3(fdot3(n, IT_row0), fdot3(n, IT_row1), fdot3(n, IT_row2))
 *           [rows = STATE_MODELVIEW_MATRIX_INVTRANS slots; n = the NORMAL
 *           input's .xyz or the current-normal constant; optionally wrapped
 *           in normalize (fmul by frsq(fdot3(n',n')).xxx, GL_NORMALIZE) or a
 *           STATE_NORMAL_SCALE multiply (GL_RESCALE_NORMAL); a shape using
 *           only some rows reads the bare fdot3s with no vec3]
 *   eye   = fold of fadd over fmul(MVT_rowk, pos.kkkk), k = 0..3
 *   u     = fmul(eye, frsq(fdot3(eye.xyz, eye.xyz)).xxxx)
 *   r     = fadd(fneg(fmul((2 n'.u).xxx, n')).xyzz, u)
 *   sphere= fadd(fmul(r, (frsq(fdot3(m,m)) * 0.5).xxxx), 0.5.xxxx),
 *           m = fadd(r, (0,0,1,0))
 *
 * and the TEXi output store is vec4 whose component j is channel j of one of
 * those (sphere j<2, r or n' j<3) or channel j of the current-texcoord
 * constant (a pass-through coordinate with no texcoord array; shapes that
 * read a texcoord INPUT beside generation are left unrecognized).  Matching
 * is strict -- an unmatched shape means the draw stays on the draw module,
 * never a wrong answer -- and the draw path re-verifies the decision
 * numerically against the interpreter on the probe's check vertices before
 * the first native draw of each constant buffer.
 */
struct wc_tg_scalar {
   nir_def *def;
   unsigned chan;
};

/* Chase through movs and vecN so (def, chan) names the producing scalar. */
static struct wc_tg_scalar
wc_tg_chase(nir_def *def, unsigned chan)
{
   struct wc_tg_scalar s = { def, chan };
   unsigned guard = 0;

   while (s.def && nir_def_instr(s.def)->type == nir_instr_type_alu &&
          guard++ < 16) {
      nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));

      if (alu->op == nir_op_mov) {
         s.chan = alu->src[0].swizzle[s.chan];
         s.def = alu->src[0].src.ssa;
      } else if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 ||
                 alu->op == nir_op_vec4) {
         if (s.chan >= nir_op_infos[alu->op].num_inputs)
            break;
         s.def = alu->src[s.chan].src.ssa;
         s.chan = alu->src[s.chan].swizzle[0];
      } else {
         break;
      }
   }
   return s;
}

static nir_alu_instr *
wc_tg_as_alu(nir_def *def, nir_op op)
{
   if (!def || nir_def_instr(def)->type != nir_instr_type_alu)
      return NULL;
   if (nir_instr_as_alu(nir_def_instr(def))->op != op)
      return NULL;
   return nir_instr_as_alu(nir_def_instr(def));
}

/* A whole-def source: swizzle identity over `n` components. */
static nir_def *
wc_tg_src_vec(const nir_alu_instr *alu, unsigned k, unsigned n)
{
   unsigned c;

   for (c = 0; c < n; c++)
      if (alu->src[k].swizzle[c] != c)
         return NULL;
   return alu->src[k].src.ssa;
}

/* A splat source: every read channel is the same component; returns it. */
static int
wc_tg_src_splat(const nir_alu_instr *alu, unsigned k, unsigned n)
{
   unsigned c;

   for (c = 1; c < n; c++)
      if (alu->src[k].swizzle[c] != alu->src[k].swizzle[0])
         return -1;
   return alu->src[k].swizzle[0];
}

/* The uniform vec4 at `slot`: softpipe-bound st NIR loads the default UBO
 * with two constant sources, block 0 and the byte offset. */
static bool
wc_tg_is_ubo_slot(nir_def *def, int slot)
{
   nir_intrinsic_instr *itr;

   if (slot < 0 || !def ||
       nir_def_instr(def)->type != nir_instr_type_intrinsic)
      return false;
   itr = nir_instr_as_intrinsic(nir_def_instr(def));
   if (itr->intrinsic != nir_intrinsic_load_ubo)
      return false;
   if (!nir_src_is_const(itr->src[0]) || nir_src_as_uint(itr->src[0]) != 0)
      return false;
   return nir_src_is_const(itr->src[1]) &&
          nir_src_as_uint(itr->src[1]) == (uint64_t)slot * 16u;
}

static bool
wc_tg_is_input(nir_def *def, int driver_location)
{
   nir_intrinsic_instr *itr;
   nir_deref_instr *deref;

   if (driver_location < 0 || !def ||
       nir_def_instr(def)->type != nir_instr_type_intrinsic)
      return false;
   itr = nir_instr_as_intrinsic(nir_def_instr(def));
   if (itr->intrinsic != nir_intrinsic_load_deref)
      return false;
   deref = nir_src_as_deref(itr->src[0]);
   if (!deref || deref->deref_type != nir_deref_type_var || !deref->var)
      return false;
   return deref->var->data.mode == nir_var_shader_in &&
          (int)deref->var->data.driver_location == driver_location;
}

static bool
wc_tg_scalar_is_const(struct wc_tg_scalar s, float value)
{
   nir_load_const_instr *lc;

   if (!s.def || nir_def_instr(s.def)->type != nir_instr_type_load_const)
      return false;
   lc = nir_instr_as_load_const(nir_def_instr(s.def));
   if (lc->def.bit_size != 32 || s.chan >= lc->def.num_components)
      return false;
   return uif(lc->value[s.chan].u32) == value;
}

/* fdot3(normal source, IT row j): returns j, or -1.  The normal source is
 * the NORMAL input's .xyz or the current-normal constant (a 3- or 4-wide
 * uniform load read .xyz). */
static int
wc_tg_nrm_dot_row(const struct wc_vs_semantics *sem, nir_def *def)
{
   nir_alu_instr *alu = wc_tg_as_alu(def, nir_op_fdot3);
   unsigned k;
   int row;

   if (!alu)
      return -1;
   for (k = 0; k < 2; k++) {
      nir_def *n = wc_tg_src_vec(alu, k, 3);
      nir_def *m = wc_tg_src_vec(alu, 1 - k, 3);

      if (!n || !m)
         continue;
      if (!wc_tg_is_input(n, sem->in_normal) &&
          !wc_tg_is_ubo_slot(n, sem->cur_normal))
         continue;
      for (row = 0; row < 3; row++)
         if (wc_tg_is_ubo_slot(m, sem->mvinv[row]))
            return row;
   }
   return -1;
}

/* The bare transformed-normal vec3: vec3(dot row 0, dot row 1, dot row 2). */
static bool
wc_tg_is_n3_core(const struct wc_vs_semantics *sem, nir_def *def)
{
   nir_alu_instr *v = wc_tg_as_alu(def, nir_op_vec3);
   unsigned c;

   if (!v)
      return false;
   for (c = 0; c < 3; c++)
      if (v->src[c].src.ssa->num_components != 1 ||
          v->src[c].swizzle[0] != 0 ||
          wc_tg_nrm_dot_row(sem, v->src[c].src.ssa) != (int)c)
         return false;
   return true;
}

/*
 * The FINAL transformed normal n' as one 3-wide def: the bare core, or the
 * core wrapped in normalize (GL_NORMALIZE) or a STATE_NORMAL_SCALE multiply
 * (GL_RESCALE_NORMAL).  Fills the wrap flags.
 */
static bool
wc_tg_is_n3_final(const struct wc_vs_semantics *sem, nir_def *def,
                  bool *normalize, bool *rescale)
{
   nir_alu_instr *alu;
   unsigned k;

   if (wc_tg_is_n3_core(sem, def)) {
      *normalize = false;
      *rescale = false;
      return true;
   }
   alu = wc_tg_as_alu(def, nir_op_fmul);
   if (!alu)
      return false;
   for (k = 0; k < 2; k++) {
      nir_def *core = wc_tg_src_vec(alu, k, 3);
      int splat = wc_tg_src_splat(alu, 1 - k, 3);
      struct wc_tg_scalar w;

      if (!core || splat < 0 || !wc_tg_is_n3_core(sem, core))
         continue;
      w = wc_tg_chase(alu->src[1 - k].src.ssa, (unsigned)splat);
      {
         nir_alu_instr *rs = wc_tg_as_alu(w.def, nir_op_frsq);

         if (rs && w.chan == 0) {
            nir_alu_instr *d3 =
               wc_tg_as_alu(rs->src[0].src.ssa, nir_op_fdot3);

            if (d3 && wc_tg_src_vec(d3, 0, 3) == core &&
                wc_tg_src_vec(d3, 1, 3) == core) {
               *normalize = true;
               *rescale = false;
               return true;
            }
         }
      }
      if (wc_tg_is_ubo_slot(w.def, sem->normal_scale) && w.chan == 0) {
         *normalize = false;
         *rescale = true;
         return true;
      }
   }
   return false;
}

/*
 * Channel `want` of n': either channel `want` of a final 3-wide n', or the
 * bare scalar row dot of row `want` (the shapes that generate fewer than
 * three coordinates skip the vec3 entirely).
 */
static bool
wc_tg_is_normal_chan(const struct wc_vs_semantics *sem, struct wc_tg_scalar s,
                     unsigned want, bool *normalize, bool *rescale)
{
   if (!s.def || want >= 3)
      return false;
   if (s.def->num_components == 1) {
      if (wc_tg_nrm_dot_row(sem, s.def) != (int)want)
         return false;
      *normalize = false;
      *rescale = false;
      return true;
   }
   return s.chan == want && wc_tg_is_n3_final(sem, s.def, normalize, rescale);
}

/*
 * The eye position: a left-leaning fadd fold over fmul(MVT_rowk, pos.kkkk),
 * all four rows exactly once, operand order free (the dump shows both).
 */
static bool
wc_tg_is_eye(const struct wc_vs_semantics *sem, nir_def *def)
{
   nir_def *terms[4];
   unsigned nterms = 0, t, k;
   bool row_seen[4] = { false, false, false, false };

   /* Flatten the fadd tree into at most four leaves. */
   terms[nterms++] = def;
   for (t = 0; t < nterms; ) {
      nir_alu_instr *alu = wc_tg_as_alu(terms[t], nir_op_fadd);
      nir_def *a, *b;

      if (!alu) {
         t++;
         continue;
      }
      a = wc_tg_src_vec(alu, 0, 4);
      b = wc_tg_src_vec(alu, 1, 4);
      if (!a || !b || nterms >= 4)
         return false;
      terms[t] = a;
      terms[nterms++] = b;
   }
   if (nterms != 4)
      return false;
   for (t = 0; t < 4; t++) {
      nir_alu_instr *mul = wc_tg_as_alu(terms[t], nir_op_fmul);
      bool ok = false;

      if (!mul)
         return false;
      for (k = 0; k < 2 && !ok; k++) {
         nir_def *m = wc_tg_src_vec(mul, k, 4);
         int splat = wc_tg_src_splat(mul, 1 - k, 4);
         unsigned row;

         if (!m || splat < 0 ||
             !wc_tg_is_input(mul->src[1 - k].src.ssa, sem->in_pos))
            continue;
         for (row = 0; row < 4; row++)
            if ((int)splat == (int)row &&
                wc_tg_is_ubo_slot(m, sem->mv_t[row]) && !row_seen[row]) {
               row_seen[row] = true;
               ok = true;
               break;
            }
      }
      if (!ok)
         return false;
   }
   return row_seen[0] && row_seen[1] && row_seen[2] && row_seen[3];
}

/* u = fmul(eye, frsq(fdot3(eye.xyz, eye.xyz)).xxxx). */
static bool
wc_tg_is_eyehat(const struct wc_vs_semantics *sem, nir_def *def)
{
   nir_alu_instr *alu = wc_tg_as_alu(def, nir_op_fmul);
   unsigned k;

   if (!alu)
      return false;
   for (k = 0; k < 2; k++) {
      nir_def *eye = wc_tg_src_vec(alu, k, 4);
      int splat = wc_tg_src_splat(alu, 1 - k, 4);
      nir_alu_instr *rs, *d3;

      if (!eye || splat != 0 || !wc_tg_is_eye(sem, eye))
         continue;
      rs = wc_tg_as_alu(alu->src[1 - k].src.ssa, nir_op_frsq);
      if (!rs)
         continue;
      d3 = wc_tg_as_alu(rs->src[0].src.ssa, nir_op_fdot3);
      if (d3 && wc_tg_src_vec(d3, 0, 3) == eye &&
          wc_tg_src_vec(d3, 1, 3) == eye)
         return true;
   }
   return false;
}

/* 2(n'.u): fmul(dot, 2.0) or fadd(dot, dot), dot = fdot3(n', u.xyz).
 * The n' here is always the 3-wide final form -- reflect and sphere consume
 * all three channels, so the vec3 is never DCE'd away. */
static bool
wc_tg_is_twice_ndotu(const struct wc_vs_semantics *sem, nir_def *def,
                     nir_def *n3)
{
   nir_alu_instr *alu = wc_tg_as_alu(def, nir_op_fmul);
   nir_def *dot = NULL;
   nir_alu_instr *d3;
   unsigned k;

   if (alu) {
      for (k = 0; k < 2; k++)
         if (wc_tg_scalar_is_const(wc_tg_chase(alu->src[1 - k].src.ssa,
                                               alu->src[1 - k].swizzle[0]),
                                   2.0f))
            dot = alu->src[k].src.ssa;
   } else {
      alu = wc_tg_as_alu(def, nir_op_fadd);
      if (alu && alu->src[0].src.ssa == alu->src[1].src.ssa &&
          alu->src[0].swizzle[0] == alu->src[1].swizzle[0])
         dot = alu->src[0].src.ssa;
   }
   if (!dot || dot->num_components != 1)
      return false;
   d3 = wc_tg_as_alu(dot, nir_op_fdot3);
   if (!d3)
      return false;
   for (k = 0; k < 2; k++) {
      nir_def *a = wc_tg_src_vec(d3, k, 3);
      nir_def *b = wc_tg_src_vec(d3, 1 - k, 3);

      if (a && b && a == n3 && wc_tg_is_eyehat(sem, b))
         return true;
   }
   return false;
}

/*
 * r = fadd(fneg(fmul((2 n'.u) splat, n')) read .xyz(z), u).  Returns the
 * n' def it used so the caller can pin one shape per shader.
 */
static bool
wc_tg_is_reflect(const struct wc_vs_semantics *sem, nir_def *def,
                 bool *normalize, bool *rescale)
{
   nir_alu_instr *alu = wc_tg_as_alu(def, nir_op_fadd);
   unsigned k;

   if (!alu || def->num_components != 4)
      return false;
   for (k = 0; k < 2; k++) {
      nir_def *u = wc_tg_src_vec(alu, k, 4);
      nir_alu_instr *neg, *mul;
      nir_def *scaled;
      unsigned j;

      if (!u || !wc_tg_is_eyehat(sem, u))
         continue;
      /* The other side: fneg(...) with swizzle .xyzz (w is junk). */
      neg = wc_tg_as_alu(alu->src[1 - k].src.ssa, nir_op_fneg);
      if (!neg)
         continue;
      for (j = 0; j < 3; j++)
         if (alu->src[1 - k].swizzle[j] != j)
            break;
      if (j != 3)
         continue;
      scaled = wc_tg_src_vec(neg, 0, 3);
      mul = scaled ? wc_tg_as_alu(scaled, nir_op_fmul) : NULL;
      if (!mul)
         continue;
      for (j = 0; j < 2; j++) {
         nir_def *n3 = wc_tg_src_vec(mul, j, 3);
         int splat = wc_tg_src_splat(mul, 1 - j, 3);

         if (!n3 || splat < 0)
            continue;
         if (!wc_tg_is_n3_final(sem, n3, normalize, rescale))
            continue;
         if (wc_tg_is_twice_ndotu(sem, mul->src[1 - j].src.ssa, n3))
            return true;
      }
   }
   return false;
}

/*
 * sphere = fadd(fmul(r, half.xxxx), 0.5.xxxx) with
 * half = fmul(frsq(fdot3(m.xyz, m.xyz)), 0.5), m = fadd(r, (0,0,1,0)).
 */
static bool
wc_tg_is_sphere(const struct wc_vs_semantics *sem, nir_def *def,
                bool *normalize, bool *rescale)
{
   nir_alu_instr *alu = wc_tg_as_alu(def, nir_op_fadd);
   unsigned k;

   if (!alu || def->num_components != 4)
      return false;
   for (k = 0; k < 2; k++) {
      nir_alu_instr *mul;
      nir_def *r = NULL;
      unsigned j;

      /* One side is the 0.5 splat constant... */
      {
         struct wc_tg_scalar h = wc_tg_chase(alu->src[1 - k].src.ssa,
                                             alu->src[1 - k].swizzle[0]);

         if (wc_tg_src_splat(alu, 1 - k, 4) < 0 ||
             !wc_tg_scalar_is_const(h, 0.5f))
            continue;
      }
      /* ...the other fmul(r, half splat). */
      mul = wc_tg_as_alu(alu->src[k].src.ssa, nir_op_fmul);
      if (!mul || wc_tg_src_vec(alu, k, 4) == NULL)
         continue;
      for (j = 0; j < 2 && !r; j++) {
         nir_def *cand = wc_tg_src_vec(mul, j, 4);
         int splat = wc_tg_src_splat(mul, 1 - j, 4);
         nir_alu_instr *half, *rs, *d3, *m;
         nir_def *msum, *halfdot = NULL;
         unsigned h;

         if (!cand || splat != 0 ||
             !wc_tg_is_reflect(sem, cand, normalize, rescale))
            continue;
         /* half = fmul(frsq(|m|^2), 0.5) in either operand order. */
         half = wc_tg_as_alu(mul->src[1 - j].src.ssa, nir_op_fmul);
         if (!half)
            continue;
         for (h = 0; h < 2 && !halfdot; h++)
            if (wc_tg_scalar_is_const(wc_tg_chase(half->src[1 - h].src.ssa,
                                                  half->src[1 - h].swizzle[0]),
                                      0.5f))
               halfdot = half->src[h].src.ssa;
         rs = halfdot ? wc_tg_as_alu(halfdot, nir_op_frsq) : NULL;
         d3 = rs ? wc_tg_as_alu(rs->src[0].src.ssa, nir_op_fdot3) : NULL;
         if (!d3)
            continue;
         msum = wc_tg_src_vec(d3, 0, 3);
         if (!msum || msum != wc_tg_src_vec(d3, 1, 3))
            continue;
         /* m = fadd(r, (0,0,1,0)) */
         m = wc_tg_as_alu(msum, nir_op_fadd);
         if (!m)
            continue;
         for (h = 0; h < 2; h++) {
            if (wc_tg_src_vec(m, h, 4) != cand)
               continue;
            if (wc_tg_scalar_is_const(wc_tg_chase(m->src[1 - h].src.ssa,
                                                  m->src[1 - h].swizzle[0]),
                                      0.0f) &&
                wc_tg_scalar_is_const(wc_tg_chase(m->src[1 - h].src.ssa,
                                                  m->src[1 - h].swizzle[1]),
                                      0.0f) &&
                wc_tg_scalar_is_const(wc_tg_chase(m->src[1 - h].src.ssa,
                                                  m->src[1 - h].swizzle[2]),
                                      1.0f))
               r = cand;
         }
      }
      if (r)
         return true;
   }
   return false;
}

/*
 * The whole texgen read: find the TEXi output store, classify each component,
 * and fill sem->texgen_*.  Strictness over coverage: any component that is
 * not sphere/reflect/normal channel j or the current-texcoord constant's
 * channel j leaves the shader unrecognized (texgen_codes 0), and the draw
 * stays on the draw module.
 */
/*
 * Classify every frsq.  ffvertex normalizes exactly three kinds of
 * vector: the lighting normal (GL_NORMALIZE -- after the inverse-transpose in
 * the eye-space form, the raw attribute or the current-normal uniform in the
 * object-space one), a positional light's vector VP = L - P, and the half
 * vector VP + (0,0,1); the latter two are fadd/fsub-rooted.  Anything else
 * leaves `known` false, and the callers that need certainty refuse.
 */
static void
wc_vs_normal_wrap_capture(struct wc_vs_semantics *sem, const nir_shader *nir)
{
   bool known = true, normalized = false;

   nir_foreach_function_impl(impl, (nir_shader *)nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_alu_instr *rs, *d3;
            nir_def *a, *b;
            nir_instr *root;

            if (instr->type != nir_instr_type_alu)
               continue;
            rs = nir_instr_as_alu(instr);
            if (rs->op != nir_op_frsq)
               continue;
            d3 = wc_tg_as_alu(rs->src[0].src.ssa, nir_op_fdot3);
            a = d3 ? wc_tg_src_vec(d3, 0, 3) : NULL;
            b = d3 ? wc_tg_src_vec(d3, 1, 3) : NULL;
            if (!a || a != b) {
               known = false;
               continue;
            }
            if (wc_tg_is_n3_core(sem, a) ||
                wc_tg_is_input(a, sem->in_normal) ||
                wc_tg_is_ubo_slot(a, sem->cur_normal)) {
               normalized = true;
               continue;
            }
            root = nir_def_instr(a);
            if (root->type == nir_instr_type_alu &&
                (nir_instr_as_alu(root)->op == nir_op_fadd ||
                 nir_instr_as_alu(root)->op == nir_op_fsub))
               continue;	/* a light vector or a half vector */
            known = false;
         }
      }
   }
   sem->lit_normal_wrap_known = known;
   sem->lit_normal_normalized = normalized;
}

static void
wc_vs_texgen_capture(struct wc_vs_semantics *sem, const nir_shader *nir)
{
   nir_foreach_function_impl(impl, (nir_shader *)nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_intrinsic_instr *itr;
            nir_deref_instr *deref;
            nir_alu_instr *v4;
            int unit;
            uint32_t codes = 0;
            bool normalize = false, rescale = false;
            bool wrap_known = false;
            unsigned j;

            if (instr->type != nir_instr_type_intrinsic)
               continue;
            itr = nir_instr_as_intrinsic(instr);
            if (itr->intrinsic != nir_intrinsic_store_deref)
               continue;
            deref = nir_src_as_deref(itr->src[0]);
            if (!deref || deref->deref_type != nir_deref_type_var ||
                !deref->var || deref->var->data.mode != nir_var_shader_out)
               continue;
            if (deref->var->data.location < VARYING_SLOT_TEX0 ||
                deref->var->data.location > VARYING_SLOT_TEX7)
               continue;
            unit = deref->var->data.location - VARYING_SLOT_TEX0;
            v4 = wc_tg_as_alu(itr->src[1].ssa, nir_op_vec4);
            if (!v4)
               continue;
            for (j = 0; j < 4; j++) {
               struct wc_tg_scalar s =
                  wc_tg_chase(v4->src[j].src.ssa, v4->src[j].swizzle[0]);
               bool nrm = false, rsc = false;
               uint32_t code = 0;

               if (j < 2 && s.chan == j &&
                   wc_tg_is_sphere(sem, s.def, &nrm, &rsc))
                  code = WC_TC_TEXGEN_SPHERE_MAP;		/* WC3C_TEXGEN_SPHERE */
               else if (j < 3 && s.chan == j &&
                        wc_tg_is_reflect(sem, s.def, &nrm, &rsc))
                  code = WC_TC_TEXGEN_REFLECTION_MAP;		/* WC3C_TEXGEN_REFLECT */
               else if (wc_tg_is_normal_chan(sem, s, j, &nrm, &rsc))
                  code = WC_TC_TEXGEN_NORMAL_MAP;		/* WC3C_TEXGEN_NORMAL */
               else if (s.chan == j &&
                        wc_tg_is_ubo_slot(s.def,
                                          unit < 8 ? sem->cur_tex[unit] : -1))
                  code = WC_TC_TEXGEN_OFF;		/* WC3C_TEXGEN_OFF: pass-through */
               else
                  break;
               if (code != WC_TC_TEXGEN_OFF) {
                  if (wrap_known && (nrm != normalize || rsc != rescale))
                     break;
                  normalize = nrm;
                  rescale = rsc;
                  wrap_known = true;
               }
               codes |= code << (8u * j);
            }
            if (j != 4 || !wrap_known)
               continue;	/* not a recognized texgen store */
            /* Q must be a pass-through (GL refuses generating it with these
             * modes), and only ONE texgen output per shader is taken. */
            if (((codes >> 24) & 0xffu) != 0xa8u || sem->texgen_out >= 0) {
               sem->texgen_out = -1;
               sem->texgen_codes = 0;
               return;
            }
            sem->texgen_out = unit;
            sem->texgen_codes = codes;
            sem->texgen_normalize = normalize;
            sem->texgen_rescale = rescale;
         }
      }
   }
}

static void
wc_vs_semantics_capture(struct wc_vs_semantics *sem, const nir_shader *nir)
{
   unsigned i;

   memset(sem, 0, sizeof(*sem));
   sem->in_normal = sem->in_color = -1;
   sem->cur_normal = sem->cur_color = -1;
   sem->normal_scale = sem->model_ambient = sem->scenecolor = -1;
   sem->in_pos = -1;
   for (i = 0; i < 8; i++)
      sem->in_tex[i] = -1;
   for (i = 0; i < 8; i++)
      sem->cur_tex[i] = -1;
   sem->texgen_out = -1;
   sem->point_att = sem->point_size = -1;
   for (i = 0; i < 4; i++)
      sem->mvp_t[i] = sem->mv_t[i] = sem->mvinv[i] = -1;
   for (i = 0; i < WC_VS_SEM_LIGHTS; i++) {
      sem->light_pos[i] = sem->light_half[i] = -1;
      sem->light_amb[i] = sem->light_dif[i] = sem->light_spec[i] = -1;
      sem->prod_amb[i] = sem->prod_dif[i] = sem->prod_spec[i] = -1;
      sem->prod_amb_b[i] = sem->prod_dif_b[i] = sem->prod_spec_b[i] = -1;
      sem->scenecolor_b = -1;
      sem->light_position[i] = sem->light_atten[i] = -1;
      sem->light_spot[i] = -1;
   }
   for (i = 0; i < 10; i++)
      sem->mat[i] = -1;

   nir_foreach_shader_in_variable(var, nir) {
      if (var->data.location == VERT_ATTRIB_POS)
         sem->in_pos = (int)var->data.driver_location;
      else if (var->data.location == VERT_ATTRIB_NORMAL)
         sem->in_normal = (int)var->data.driver_location;
      else if (var->data.location == VERT_ATTRIB_COLOR0)
         sem->in_color = (int)var->data.driver_location;
      else if (var->data.location >= VERT_ATTRIB_TEX0 &&
               var->data.location <= VERT_ATTRIB_TEX7)
         sem->in_tex[var->data.location - VERT_ATTRIB_TEX0] =
            (int)var->data.driver_location;
      else
         /*
          * ANY OTHER vertex input makes a lit program one this reader does
          * not model, and the only honest answer is to refuse it.  The case
          * that found this: glMaterial between glVertex calls (legal, and
          * piglit's gl-1.0-dlist-materials does it) becomes a per-vertex
          * MATERIAL attribute, which the engine cannot take -- it reads the
          * material from registers, so every vertex would light with the
          * last one.  The hole predates it; the flat-shading refusal
          * happened to mask it, and allowing flat lit draws exposed it.
          */
         sem->unsupported = true;
   }
   nir_foreach_variable_with_modes(var, nir, nir_var_uniform) {
      const gl_state_index16 *t;
      int loc = (int)var->data.driver_location;
      unsigned l;

      if (!var->num_state_slots || !var->state_slots)
         continue;
      t = var->state_slots[0].tokens;
      switch (t[0]) {
      case STATE_LIGHT:
         sem->lit = true;
         l = t[1];
         if (l >= WC_VS_SEM_LIGHTS) {
            sem->unsupported = true;
            break;
         }
         if (t[2] == STATE_AMBIENT)
            sem->light_amb[l] = loc;
         else if (t[2] == STATE_DIFFUSE)
            sem->light_dif[l] = loc;
         else if (t[2] == STATE_SPECULAR)
            sem->light_spec[l] = loc;
         else if (t[2] == STATE_ATTENUATION) {
            /* ABI 1.48: the attenuated complex form. */
            sem->light_atten[l] = loc;
            sem->attenuated = true;
         } else
            sem->unsupported = true;	/* position, spot */
         break;
      case STATE_LIGHT_POSITION_NORMALIZED:
         sem->lit = true;
         if (t[1] < WC_VS_SEM_LIGHTS)
            sem->light_pos[t[1]] = loc;
         else
            sem->unsupported = true;
         break;
      case STATE_LIGHT_HALF_VECTOR:
         sem->lit = true;
         if (t[1] < WC_VS_SEM_LIGHTS)
            sem->light_half[t[1]] = loc;
         else
            sem->unsupported = true;
         break;
      case STATE_LIGHTPROD:
         sem->lit = true;
         l = t[1];
         if (l >= WC_VS_SEM_LIGHTS) {
            sem->unsupported = true;
            break;
         }
         if (t[2] == MAT_ATTRIB_FRONT_AMBIENT)
            sem->prod_amb[l] = loc;
         else if (t[2] == MAT_ATTRIB_FRONT_DIFFUSE)
            sem->prod_dif[l] = loc;
         else if (t[2] == MAT_ATTRIB_FRONT_SPECULAR)
            sem->prod_spec[l] = loc;
         else if (t[2] == MAT_ATTRIB_BACK_AMBIENT) {
            sem->prod_amb_b[l] = loc;
            sem->two_sided = true;
         } else if (t[2] == MAT_ATTRIB_BACK_DIFFUSE) {
            sem->prod_dif_b[l] = loc;
            sem->two_sided = true;
         } else if (t[2] == MAT_ATTRIB_BACK_SPECULAR) {
            sem->prod_spec_b[l] = loc;
            sem->two_sided = true;
         } else
            sem->unsupported = true;
         break;
      case STATE_MATERIAL:
         if (t[1] < 10) {
            sem->mat[t[1]] = loc;
            if (t[1] & 1)
               sem->two_sided = true;	/* the BACK material */
         } else
            sem->unsupported = true;
         break;
      case STATE_LIGHTMODEL_AMBIENT:
         sem->lit = true;
         sem->model_ambient = loc;
         break;
      case STATE_LIGHTMODEL_SCENECOLOR:
         sem->lit = true;
         if (t[1] == 0)
            sem->scenecolor = loc;
         else if (t[1] == 1) {
            sem->scenecolor_b = loc;	/* the BACK face's scene colour */
            sem->two_sided = true;
         } else
            sem->unsupported = true;
         break;
      case STATE_LIGHT_POSITION:
         sem->lit = true;
         /* ABI 1.48: the positional complex form. */
         sem->positional = true;
         if (t[1] < WC_VS_SEM_LIGHTS)
            sem->light_position[t[1]] = loc;
         else
            sem->unsupported = true;
         break;
      case STATE_LIGHT_SPOT_DIR_NORMALIZED:
         sem->lit = true;
         /* ABI 1.48: the spot complex form (xyz = normalized direction,
          * w = cos cutoff). */
         sem->spot = true;
         if (t[1] < WC_VS_SEM_LIGHTS)
            sem->light_spot[t[1]] = loc;
         else
            sem->unsupported = true;
         break;
      case STATE_LIGHT_ATTENUATION_ARRAY:
      case STATE_LIGHT_POSITION_NORMALIZED_ARRAY:
      case STATE_LIGHTPROD_ARRAY_FRONT:
      case STATE_LIGHTPROD_ARRAY_BACK:
      case STATE_LIGHTPROD_ARRAY_TWOSIDE:
         sem->lit = true;
         sem->unsupported = true;
         break;
      case STATE_MODELVIEW_MATRIX_INVTRANS:
         sem->eye_space = true;
         /* ffvertex usually registers each row alone, but a RANGED
          * declaration (first..last rows in one uniform) also appears; the
          * rows then occupy consecutive slots. */
         if (t[2] <= t[3] && t[3] < 4)
            for (l = t[2]; l <= (unsigned)t[3]; l++)
               sem->mvinv[l] = loc + (int)(l - t[2]);
         break;
      case STATE_MODELVIEW_MATRIX_TRANSPOSE:
         if (t[2] <= t[3] && t[3] < 4)
            for (l = t[2]; l <= (unsigned)t[3]; l++)
               sem->mv_t[l] = loc + (int)(l - t[2]);
         break;
      case STATE_MVP_MATRIX_TRANSPOSE:
         if (t[2] == t[3] && t[2] < 4)
            sem->mvp_t[t[2]] = loc;
         break;
      case STATE_NORMAL_SCALE:
         sem->normal_scale = loc;
         break;
      case STATE_POINT_ATTENUATION:
         sem->point_att = loc;
         break;
      case STATE_POINT_SIZE_CLAMPED:
         sem->point_size = loc;
         break;
      case STATE_CURRENT_ATTRIB:
         if (t[1] == VERT_ATTRIB_NORMAL)
            sem->cur_normal = loc;
         else if (t[1] == VERT_ATTRIB_COLOR0)
            sem->cur_color = loc;
         else if (t[1] >= VERT_ATTRIB_TEX0 && t[1] <= VERT_ATTRIB_TEX7)
            sem->cur_tex[t[1] - VERT_ATTRIB_TEX0] = loc;
         break;
      default:
         break;
      }
   }
   /*
    * GL_NORMALIZE leaves no state slot behind: ffvertex_prog.c's
    * get_transformed_normal() emits normalize_vec3 (fdot3, frsq, fmul) on
    * the normal in place of the STATE_NORMAL_SCALE multiply.  In the
    * object-space directional form this ABI takes, that frsq is the only one
    * Mesa emits -- a positional light, a local viewer or an eye-space half
    * vector load STATE_LIGHT_POSITION / STATE_MODELVIEW_MATRIX_INVTRANS
    * first and are refused on those.  The lit routines dot the normal
    * exactly as sent (draw-elements-vs-inputs read N.L = 1 for a raw
    * (1,1,1) under GL_NORMALIZE), so a normalizing program stays on the
    * draw module.
    */
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_frsq)
               sem->normalize = true;
         }
      }
   }

   /*
    * ABI 1.50: the texgen shape, an instruction read (no state slot names
    * sphere/normal/reflection generation).  ABI 1.52 runs it for LIT
    * shaders too: the TEXi store's DAG is the same either way (both go
    * through ffvertex's one get_transformed_normal), and the lighting
    * arithmetic lives on the colour output, which this reader never walks.
    * Gating it on !lit also disarmed the probe's NaN exemption, so a lit
    * texgen draw could not even be probed.
    */
   wc_vs_texgen_capture(sem, nir);
   if (sem->lit)
      wc_vs_normal_wrap_capture(sem, nir);
}

static struct wc_vs_semantics *
wc_vs_semantics_find(struct wildcat_vbuf_render *wvr, const void *tokens)
{
   unsigned i;

   if (!tokens)
      return NULL;
   for (i = 0; i < WC_VS_SEM_MAX; i++)
      if (wvr->vs_sem[i].valid && wvr->vs_sem[i].tokens == tokens)
         return &wvr->vs_sem[i];
   return NULL;
}

/*
 * wc_ffl: the CPU fixed-function T&L executor.
 *
 * When a lit draw's form is outside the ENGINE's ABI (positional, attenuated
 * or spot lights, local viewer, several lights, GL_NORMALIZE beside them),
 * the draw falls back to the draw module and Mesa interprets the generated
 * vertex program ONE TGSI INSTRUCTION AT A TIME -- 75% of every
 * planet_asteroid_belt_bench cycle (perf: fetch_src_file_channel
 * 26.6%...).  The program is not arbitrary: it is ffvertex_prog.c's
 * fixed-function formula over state-tagged uniforms this driver already
 * captures (wc_vs_semantics).  So execute the FORMULA in plain C instead of
 * the tokens, by swapping draw_vertex_shader::run_linear.
 *
 * The safety design is the token reader's (wc_hwtl_recognise): eligibility
 * is optimistic, and the first WC_FFL_VERIFY calls run BOTH the interpreter
 * and this executor over the same vertices and compare every output channel;
 * only agreement promotes the executor, and any disagreement poisons the
 * shader for the process's life and restores the interpreter.  Shapes the
 * slots cannot discriminate (GL_NORMALIZE vs raw eye-space normals, a local
 * viewer's half vector) are therefore guessed at the common case and
 * ARBITRATED BY MEASUREMENT, never trusted.
 *
 * This accelerates the FALLBACK without reclassifying anything: the
 * hardware-T&L refusal counters (which the twolights/normalize probe arms
 * require) count exactly as before.
 */
#define WC_FFL_MAX	16
#define WC_FFL_VERIFY	4
struct wc_ffl {
   struct draw_vertex_shader *dvs;	/* key; wrapped while present */
   struct wc_vs_semantics sem;
   /* The unlit attenuated-point form (wc_ffl_eligible_points): position,
    * colour-0 and texcoord copies, and the point size. */
   bool unlit;
   int out_psize;
   int pass_col;			/* pass[] entry of colour 0, or -1 */
   int out_pos, out_col0;
   struct { uint8_t out, in; } pass[8];	/* texcoord passthroughs */
   unsigned npass;
   unsigned max_slot;			/* highest constant slot read */
   int verified;			/* <0 poisoned, >=WC_FFL_VERIFY trusted */
   void (*orig_run_linear)(WC_DRAW_RUN_LINEAR_CTX_PARM
                           struct draw_vertex_shader *,
                           const float (*)[4], float (*)[4],
                           const struct draw_buffer_info *,
                           unsigned, unsigned, unsigned, const unsigned *);
};
static struct wc_ffl wc_ffl_tab[WC_FFL_MAX];
static simple_mtx_t wc_ffl_mtx = SIMPLE_MTX_INITIALIZER;

static struct wc_ffl *
wc_ffl_find(struct draw_vertex_shader *dvs)
{
   unsigned i;

   for (i = 0; i < WC_FFL_MAX; i++)
      if (wc_ffl_tab[i].dvs == dvs)
         return &wc_ffl_tab[i];
   return NULL;
}

static inline float
wc_ffl_dot3(const float a[4], const float b[4])
{
   return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/*
 * One vertex of ffvertex_prog.c's formula, transcribed arm for arm --
 * position-invariant MVP transform, eye position, INVTRANS normal with
 * normalize/rescale, per-light VPpli/attenuation/half/LIT, the LIGHTPROD
 * accumulation, and the pre-lighting alpha store.  `C` indexes vec4 constant
 * slots exactly as the captured driver_locations do.
 */
static void
wc_ffl_vertex(const struct wc_ffl *f, const float (*C)[4],
              const float (*in)[4], float (*out)[4], bool clamp_color)
{
   const struct wc_vs_semantics *sem = &f->sem;
   const float *pos = in[sem->in_pos];
   float eye[4] = { 0, 0, 0, 0 };
   float n[3];
   float rgb[3], alpha;
   bool have_eye = false;
   unsigned i, li;

   /* clip position = sum over components of MVP^T rows (the columns) */
   {
      float *o = out[f->out_pos];

      for (i = 0; i < 4; i++)
         o[i] = C[sem->mvp_t[0]][i] * pos[0] +
                C[sem->mvp_t[1]][i] * pos[1] +
                C[sem->mvp_t[2]][i] * pos[2] +
                C[sem->mvp_t[3]][i] * pos[3];
   }

   /* the normal, in the lighting space */
   if (sem->in_normal >= 0) {
      const float *nin = in[sem->in_normal];

      if (sem->mvinv[0] >= 0) {
         n[0] = wc_ffl_dot3(nin, C[sem->mvinv[0]]);
         n[1] = wc_ffl_dot3(nin, C[sem->mvinv[1]]);
         n[2] = wc_ffl_dot3(nin, C[sem->mvinv[2]]);
      } else {
         n[0] = nin[0]; n[1] = nin[1]; n[2] = nin[2];
      }
      if (sem->normal_scale >= 0) {
         float s = C[sem->normal_scale][0];

         n[0] *= s; n[1] *= s; n[2] *= s;
      } else if (sem->normalize) {
         float d = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
         float r = 1.0f / sqrtf(d);

         n[0] *= r; n[1] *= r; n[2] *= r;
      }
   } else {
      n[0] = n[1] = 0.0f; n[2] = 1.0f;
   }

   /* scene colour base; alpha is stored pre-lighting (ffvertex
    * store_output_pre_lighting) and the lights touch RGB only */
   rgb[0] = C[sem->scenecolor][0];
   rgb[1] = C[sem->scenecolor][1];
   rgb[2] = C[sem->scenecolor][2];
   alpha = C[sem->scenecolor][3];

   for (li = 0; li < WC_VS_SEM_LIGHTS; li++) {
      const bool directional = sem->light_pos[li] >= 0;
      const bool positional = sem->light_position[li] >= 0;
      float VP[3], att = -1.0f /* <0: no attenuation factor at all */;
      float lit_y, lit_z;
      float dist_rsq = 0.0f;
      const float *amb, *dif, *spec;
      bool shininess_zero = sem->mat[8] < 0;

      if (!directional && !positional)
         continue;

      if (directional) {
         VP[0] = C[sem->light_pos[li]][0];
         VP[1] = C[sem->light_pos[li]][1];
         VP[2] = C[sem->light_pos[li]][2];
      } else {
         const float *P = C[sem->light_position[li]];

         if (!have_eye) {
            for (i = 0; i < 4; i++)
               eye[i] = C[sem->mv_t[0]][i] * pos[0] +
                        C[sem->mv_t[1]][i] * pos[1] +
                        C[sem->mv_t[2]][i] * pos[2] +
                        C[sem->mv_t[3]][i] * pos[3];
            have_eye = true;
         }
         VP[0] = P[0] - eye[0];
         VP[1] = P[1] - eye[1];
         VP[2] = P[2] - eye[2];
         dist_rsq = 1.0f / sqrtf(VP[0] * VP[0] + VP[1] * VP[1] +
                                 VP[2] * VP[2]);
         VP[0] *= dist_rsq; VP[1] *= dist_rsq; VP[2] *= dist_rsq;
         if (sem->light_atten[li] >= 0) {
            const float *A = C[sem->light_atten[li]];
            float d = 1.0f / dist_rsq;

            att = 1.0f / (A[0] + A[1] * d + A[2] * d * d);
         }
      }

      {
         float dotNL = n[0] * VP[0] + n[1] * VP[1] + n[2] * VP[2];

         if (!shininess_zero) {
            float half[3], dotNH, w;

            if (directional && sem->light_half[li] >= 0) {
               half[0] = C[sem->light_half[li]][0];
               half[1] = C[sem->light_half[li]][1];
               half[2] = C[sem->light_half[li]][2];
            } else {
               float h0 = VP[0], h1 = VP[1], h2 = VP[2] + 1.0f;
               float r = 1.0f / sqrtf(h0 * h0 + h1 * h1 + h2 * h2);

               half[0] = h0 * r; half[1] = h1 * r; half[2] = h2 * r;
            }
            dotNH = n[0] * half[0] + n[1] * half[1] + n[2] * half[2];
            lit_y = dotNL > 0.0f ? dotNL : 0.0f;
            w = C[sem->mat[8]][0];
            w = w > 128.0f ? 128.0f : (w < -128.0f ? -128.0f : w);
            lit_z = dotNL <= 0.0f ? 0.0f :
                    powf(dotNH > 0.0f ? dotNH : 0.0f, w);
         } else {
            /* emit_degenerate_lit */
            lit_y = dotNL > 0.0f ? dotNL : 0.0f;
            lit_z = dotNL > 0.0f ? 1.0f : 0.0f;
         }
      }

      amb = C[sem->prod_amb[li]];
      dif = C[sem->prod_dif[li]];
      spec = C[sem->prod_spec[li]];
      if (att >= 0.0f) {
         rgb[0] += att * (amb[0] + lit_y * dif[0] + lit_z * spec[0]);
         rgb[1] += att * (amb[1] + lit_y * dif[1] + lit_z * spec[1]);
         rgb[2] += att * (amb[2] + lit_y * dif[2] + lit_z * spec[2]);
      } else {
         rgb[0] += amb[0] + lit_y * dif[0] + lit_z * spec[0];
         rgb[1] += amb[1] + lit_y * dif[1] + lit_z * spec[1];
         rgb[2] += amb[2] + lit_y * dif[2] + lit_z * spec[2];
      }
   }

   {
      float *o = out[f->out_col0];

      if (clamp_color) {
         o[0] = SATURATE(rgb[0]);
         o[1] = SATURATE(rgb[1]);
         o[2] = SATURATE(rgb[2]);
         o[3] = SATURATE(alpha);
      } else {
         o[0] = rgb[0]; o[1] = rgb[1]; o[2] = rgb[2]; o[3] = alpha;
      }
   }

   for (i = 0; i < f->npass; i++) {
      const float *s = in[f->pass[i].in];
      float *o = out[f->pass[i].out];

      o[0] = s[0]; o[1] = s[1]; o[2] = s[2]; o[3] = s[3];
   }
}

/*
 * The unlit attenuated-point program, ffvertex's formula:
 *
 *   clip   = MVP * pos
 *   d      = |(MV * pos).z|
 *   factor = d * (d * c + b) + a           (a, b, c) = STATE_POINT_ATTENUATION
 *   psize  = clamp(rsq(factor) * size, min, max)
 *                                          STATE_POINT_SIZE_CLAMPED
 *
 * (build_atten_pointsize; the TGSI's RSQ is 1/sqrtf, no fabs.)  Only
 * PSIZE.x is written, as the program writes it.
 */
static void
wc_ffl_vertex_points(const struct wc_ffl *f, const float (*C)[4],
                     const float (*in)[4], float (*out)[4], bool clamp_color)
{
   const struct wc_vs_semantics *sem = &f->sem;
   const float *pos = in[sem->in_pos];
   float *o = out[f->out_pos];
   unsigned i;

   for (i = 0; i < 4; i++)
      o[i] = C[sem->mvp_t[0]][i] * pos[0] +
             C[sem->mvp_t[1]][i] * pos[1] +
             C[sem->mvp_t[2]][i] * pos[2] +
             C[sem->mvp_t[3]][i] * pos[3];
   if (f->out_psize >= 0) {
      const float *att = C[sem->point_att], *sz = C[sem->point_size];
      float d = fabsf(C[sem->mv_t[0]][2] * pos[0] +
                      C[sem->mv_t[1]][2] * pos[1] +
                      C[sem->mv_t[2]][2] * pos[2] +
                      C[sem->mv_t[3]][2] * pos[3]);
      float size = (1.0f / sqrtf(d * (d * att[2] + att[1]) + att[0])) *
                   sz[0];

      size = size > sz[1] ? size : sz[1];
      out[f->out_psize][0] = size < sz[2] ? size : sz[2];
   }
   for (i = 0; i < f->npass; i++) {
      const float *s = in[f->pass[i].in];
      float *t = out[f->pass[i].out];

      /* The colour copy is the clamped variant's MOV_SAT under
       * GL_CLAMP_VERTEX_COLOR, as the lit form's colour is. */
      if (clamp_color && (int)i == f->pass_col) {
         t[0] = SATURATE(s[0]); t[1] = SATURATE(s[1]);
         t[2] = SATURATE(s[2]); t[3] = SATURATE(s[3]);
      } else {
         t[0] = s[0]; t[1] = s[1]; t[2] = s[2]; t[3] = s[3];
      }
   }
}

static void
wc_ffl_run_batch(const struct wc_ffl *f, const float (*C)[4],
                 const float (*input)[4], float (*output)[4],
                 unsigned count, unsigned input_stride,
                 unsigned output_stride, bool clamp_color)
{
   unsigned v;

   for (v = 0; v < count; v++) {
      if (f->unlit)
         wc_ffl_vertex_points(f, C, input, output, clamp_color);
      else
         wc_ffl_vertex(f, C, input, output, clamp_color);
      input = (const float (*)[4])((const char *)input + input_stride);
      output = (float (*)[4])((char *)output + output_stride);
   }
}

static void
wc_ffl_run_linear(WC_DRAW_RUN_LINEAR_CTX_PARM_NAMED
                  struct draw_vertex_shader *shader,
                  const float (*input)[4], float (*output)[4],
                  const struct draw_buffer_info *constants,
                  unsigned count, unsigned input_stride,
                  unsigned output_stride, const unsigned *fetch_elts)
{
   struct wc_ffl *f;
   const float (*C)[4];
   bool clamp_color = WC_DRAW_RASTERIZER(shader)->clamp_vertex_color;

   simple_mtx_lock(&wc_ffl_mtx);
   f = wc_ffl_find(shader);
   simple_mtx_unlock(&wc_ffl_mtx);
   /* Installed and removed on the shader's own context thread, so a missing
    * entry cannot happen while this function is the hook. */
   if (!f)
      return;
   if (f->verified < 0 || !constants[0].ptr ||
       (size_t)(f->max_slot + 1) * 16 > constants[0].size) {
      f->orig_run_linear(WC_DRAW_RUN_LINEAR_CTX_ARG shader, input, output, constants, count,
                         input_stride, output_stride, fetch_elts);
      return;
   }
   C = (const float (*)[4])constants[0].ptr;

   if (f->verified < WC_FFL_VERIFY) {
      /* Verification lap: both engines over the same vertices, every output
       * channel compared.  The interpreter's result is what is HANDED ON, so
       * a disagreement never shows a wrong pixel -- it only poisons. */
      unsigned nout = shader->info.num_outputs;
      size_t bytes = (size_t)count * output_stride;
      float (*mine)[4] = malloc(bytes);
      bool ok = true;

      f->orig_run_linear(WC_DRAW_RUN_LINEAR_CTX_ARG shader, input, output, constants, count,
                         input_stride, output_stride, fetch_elts);
      if (!mine)
         return;
      wc_ffl_run_batch(f, C, input, mine, count, input_stride,
                       output_stride, clamp_color);
      for (unsigned v = 0; ok && v < count; v++) {
         const float *a = (const float *)((const char *)output +
                                          (size_t)v * output_stride);
         const float *b = (const float *)((const char *)mine +
                                          (size_t)v * output_stride);

         for (unsigned c = 0; c < nout * 4; c++) {
            float d = a[c] - b[c];

            /* The program writes PSIZE.x alone; the other three channels
             * of that output hold whatever the buffers held. */
            if ((int)(c / 4) == f->out_psize && (c & 3))
               continue;
            if (!(fabsf(d) <= 1e-4f + 1e-3f * fabsf(a[c]))) {
               ok = false;
               if (wildcat_trace_enabled())
                  mesa_logw("wildcat: CPU T&L mismatch: vertex %u output "
                            "%u.%c interpreter %g, transcription %g "
                            "(%s form, %u outputs)\n", v, c / 4u,
                            "xyzw"[c & 3u], a[c], b[c],
                            f->unlit ? "point" : "lit", nout);
               break;
            }
         }
      }
      free(mine);
      simple_mtx_lock(&wc_ffl_mtx);
      if (!ok) {
         f->verified = -1;
         wc_ffl_poisoned++;
      } else if (f->verified >= 0 && count) {
         f->verified++;
      }
      simple_mtx_unlock(&wc_ffl_mtx);
      if (!ok)
         mesa_logw("wildcat: CPU T&L executor DISAGREED with the "
                   "interpreter for this vertex program -- poisoned, "
                   "the interpreter keeps it\n");
      return;
   }

   wc_ffl_run_batch(f, C, input, output, count, input_stride,
                    output_stride, clamp_color);
   wc_ffl_runs++;
   wc_ffl_verts += count;
}

/*
 * Eligibility, from the captured semantics plus the TGSI output map.
 * Optimistic where the slots cannot discriminate; the verification lap
 * arbitrates.  Returns false and leaves the shader alone for any output or
 * light form outside the transcription above.
 */
/* Say why a lit program was left to the interpreter; trace-gated. */
#define WC_FFL_NO(why) do { \
      if (wildcat_trace_enabled()) \
         mesa_logw("wildcat: CPU T&L not eligible: %s\n", (why)); \
      return false; \
   } while (0)

static bool
wc_ffl_eligible(const struct wc_vs_semantics *sem,
                struct draw_vertex_shader *dvs, struct wc_ffl *out)
{
   const struct tgsi_shader_info *info = &dvs->info;
   unsigned i, li;
   bool any_light = false;

   if (!sem->lit || sem->in_pos < 0 || sem->scenecolor < 0)
      WC_FFL_NO("unlit, no position input, or no scenecolor slot");
   if (info->uses_vertexid || info->uses_instanceid || info->uses_basevertex)
      WC_FFL_NO("uses a system value");
   for (i = 0; i < 4; i++)
      if (sem->mvp_t[i] < 0)
         WC_FFL_NO("MVP transpose rows not captured");
   /* An eye-space normal transform needs all three INVTRANS rows. */
   if (sem->eye_space &&
       (sem->mvinv[0] < 0 || sem->mvinv[1] < 0 || sem->mvinv[2] < 0))
      WC_FFL_NO("eye space without full INVTRANS rows");
   if (sem->two_sided)
      WC_FFL_NO("two-sided lighting (one colour is transcribed)");
   /* Colour-material (products computed from the vertex colour) is not
    * transcribed; its signature is a STATE_LIGHT colour term. */
   for (li = 0; li < WC_VS_SEM_LIGHTS; li++)
      if (sem->light_amb[li] >= 0 || sem->light_dif[li] >= 0 ||
          sem->light_spec[li] >= 0)
         WC_FFL_NO("colour material (STATE_LIGHT colour term)");
   /* The normal itself: a lit vertex without a normal ATTRIBUTE reads the
    * current-normal constant, which the draw module has already folded into
    * the input array -- in_normal >= 0 covers both.  A missing input means a
    * shape this transcription does not know. */
   if (sem->in_normal < 0)
      WC_FFL_NO("no normal input");

   out->max_slot = 0;
   for (li = 0; li < WC_VS_SEM_LIGHTS; li++) {
      const bool directional = sem->light_pos[li] >= 0;
      const bool positional = sem->light_position[li] >= 0;

      if (!directional && !positional)
         continue;
      if (directional && positional)
         WC_FFL_NO("a light both directional and positional");
      if (sem->light_spot[li] >= 0)
         WC_FFL_NO("a spot light (not transcribed)");
      if (positional &&
          (sem->mv_t[0] < 0 || sem->mv_t[1] < 0 ||
           sem->mv_t[2] < 0 || sem->mv_t[3] < 0))
         WC_FFL_NO("positional light without MV transpose rows");
      if (directional && sem->mat[8] >= 0 && sem->light_half[li] < 0)
         WC_FFL_NO("shiny directional light without a half vector");
      if (sem->prod_amb[li] < 0 || sem->prod_dif[li] < 0 ||
          sem->prod_spec[li] < 0)
         WC_FFL_NO("a light without full LIGHTPROD slots");
      any_light = true;
   }
   if (!any_light)
      WC_FFL_NO("no usable light");

   /* The outputs: position, one front colour, texcoord passthroughs. */
   out->unlit = false;
   out->out_psize = out->pass_col = -1;
   out->out_pos = out->out_col0 = -1;
   out->npass = 0;
   for (i = 0; i < info->num_outputs; i++) {
      switch (info->output_semantic_name[i]) {
      case TGSI_SEMANTIC_POSITION:
         out->out_pos = (int)i;
         break;
      case TGSI_SEMANTIC_COLOR:
         if (info->output_semantic_index[i] != 0)
            WC_FFL_NO("a second colour output");
         out->out_col0 = (int)i;
         break;
      case TGSI_SEMANTIC_TEXCOORD: {
         unsigned u = info->output_semantic_index[i];

         if (u >= 8 || sem->in_tex[u] < 0 || out->npass >= 8)
            WC_FFL_NO("a texcoord output without its input");
         out->pass[out->npass].out = (uint8_t)i;
         out->pass[out->npass].in = (uint8_t)sem->in_tex[u];
         out->npass++;
         break;
      }
      default:
         WC_FFL_NO("an output outside pos/colour0/texcoord");
      }
   }
   if (out->out_pos < 0 || out->out_col0 < 0)
      WC_FFL_NO("missing position or colour output");

   /* The highest constant slot the executor will read. */
   {
      int slots[] = {
         sem->mvp_t[0], sem->mvp_t[1], sem->mvp_t[2], sem->mvp_t[3],
         sem->mv_t[0], sem->mv_t[1], sem->mv_t[2], sem->mv_t[3],
         sem->mvinv[0], sem->mvinv[1], sem->mvinv[2],
         sem->normal_scale, sem->scenecolor, sem->mat[8],
      };

      for (i = 0; i < ARRAY_SIZE(slots); i++)
         if (slots[i] > (int)out->max_slot)
            out->max_slot = (unsigned)slots[i];
      for (li = 0; li < WC_VS_SEM_LIGHTS; li++) {
         int ls[] = { sem->light_pos[li], sem->light_half[li],
                      sem->light_position[li], sem->light_atten[li],
                      sem->prod_amb[li], sem->prod_dif[li],
                      sem->prod_spec[li] };

         for (i = 0; i < ARRAY_SIZE(ls); i++)
            if (ls[i] > (int)out->max_slot)
               out->max_slot = (unsigned)ls[i];
      }
   }
   return true;
}

/*
 * The unlit attenuated-point form (wc_ffl_vertex_points): what yquake2's
 * particles run through the draw module, one TGSI instruction at a time,
 * because hardware T&L takes no points.  Position, colour-0 and texcoord
 * copies, and the point size.  The same verification lap arbitrates: an
 * output that is not a plain copy, or anything else the formula does not
 * reproduce, poisons the program.
 */
static bool
wc_ffl_eligible_points(const struct wc_vs_semantics *sem,
                       struct draw_vertex_shader *dvs, struct wc_ffl *out)
{
   const struct tgsi_shader_info *info = &dvs->info;
   unsigned i;

   if (sem->lit || sem->in_pos < 0)
      WC_FFL_NO("lit, or no position input");
   if (info->uses_vertexid || info->uses_instanceid || info->uses_basevertex)
      WC_FFL_NO("uses a system value");
   for (i = 0; i < 4; i++)
      if (sem->mvp_t[i] < 0 || sem->mv_t[i] < 0)
         WC_FFL_NO("MVP or MV transpose rows not captured");
   if (sem->point_att < 0 || sem->point_size < 0)
      WC_FFL_NO("no point attenuation state");

   out->unlit = true;
   out->out_pos = out->out_col0 = out->out_psize = out->pass_col = -1;
   out->npass = 0;
   for (i = 0; i < info->num_outputs; i++) {
      switch (info->output_semantic_name[i]) {
      case TGSI_SEMANTIC_POSITION:
         out->out_pos = (int)i;
         break;
      case TGSI_SEMANTIC_PSIZE:
         out->out_psize = (int)i;
         break;
      case TGSI_SEMANTIC_COLOR:
         /* The particles' per-vertex colour: a copy, saturated in the
          * clamped variant (measured: input 1.07, interpreter 1.0). */
         if (info->output_semantic_index[i] != 0 || sem->in_color < 0 ||
             out->npass >= 8)
            WC_FFL_NO("a colour output other than colour 0 from its input");
         out->pass_col = (int)out->npass;
         out->pass[out->npass].out = (uint8_t)i;
         out->pass[out->npass].in = (uint8_t)sem->in_color;
         out->npass++;
         break;
      case TGSI_SEMANTIC_TEXCOORD: {
         unsigned u = info->output_semantic_index[i];

         if (u >= 8 || sem->in_tex[u] < 0 || out->npass >= 8)
            WC_FFL_NO("a texcoord output without its input");
         out->pass[out->npass].out = (uint8_t)i;
         out->pass[out->npass].in = (uint8_t)sem->in_tex[u];
         out->npass++;
         break;
      }
      default:
         WC_FFL_NO("an output outside pos/colour0/texcoord/psize");
      }
   }
   if (out->out_pos < 0 || out->out_psize < 0)
      WC_FFL_NO("missing position or point-size output");

   out->max_slot = 0;
   {
      int slots[] = {
         sem->mvp_t[0], sem->mvp_t[1], sem->mvp_t[2], sem->mvp_t[3],
         sem->mv_t[0], sem->mv_t[1], sem->mv_t[2], sem->mv_t[3],
         sem->point_att, sem->point_size,
      };

      for (i = 0; i < ARRAY_SIZE(slots); i++)
         if (slots[i] > (int)out->max_slot)
            out->max_slot = (unsigned)slots[i];
   }
   return true;
}

static void *
wildcat_create_vs_state(struct pipe_context *pipe,
                        const struct pipe_shader_state *templ)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);
   struct wc_vs_semantics sem;
   bool have = false;
   void *ret;

   /* Read the tags BEFORE softpipe's create: nir_to_tgsi frees the NIR. */
   if (wvr && templ->type == PIPE_SHADER_IR_NIR && templ->ir.nir) {
      wc_vs_semantics_capture(&sem, templ->ir.nir);
      have = true;
   }
   ret = wildcat_orig_create_vs_state(pipe, templ);
   if (ret && have) {
      const struct sp_vertex_shader *sp = ret;
      struct wc_vs_semantics *slot = NULL;
      unsigned i;

      for (i = 0; i < WC_VS_SEM_MAX && !slot; i++)
         if (!wvr->vs_sem[i].valid)
            slot = &wvr->vs_sem[i];
      if (!slot) {
         slot = &wvr->vs_sem[wvr->vs_sem_next];
         wvr->vs_sem_next = (wvr->vs_sem_next + 1u) % WC_VS_SEM_MAX;
      }
      *slot = sem;
      /* The draw module DUPLICATES the tokens (draw_create_vs_exec), and
       * draw->vs.vertex_shader->state.tokens is that copy: key on it. */
      slot->tokens = sp->draw_data ? sp->draw_data->state.tokens :
                                     sp->shader.tokens;
      slot->valid = true;

      /*
       * The CPU fixed-function T&L executor: when the captured form
       * qualifies, swap the draw shader's run_linear for the C transcription
       * (verification-gated; see wc_ffl_run_linear).  WILDCAT_FFL=0 keeps
       * the interpreter as the reference arm.
       */
      if (sp->draw_data && (sem.lit || sem.point_att >= 0)) {
         static int ffl_enabled = -1;
         struct wc_ffl cand = {0};

         if (ffl_enabled < 0)
            ffl_enabled = debug_get_bool_option("WILDCAT_FFL", true);
         if (ffl_enabled &&
             (sem.lit ? wc_ffl_eligible(&sem, sp->draw_data, &cand) :
                        wc_ffl_eligible_points(&sem, sp->draw_data, &cand))) {
            struct wc_ffl *fslot = NULL;

            cand.dvs = sp->draw_data;
            cand.sem = sem;
            cand.verified = 0;
            cand.orig_run_linear = sp->draw_data->run_linear;
            simple_mtx_lock(&wc_ffl_mtx);
            /* A context torn down without per-shader deletes can leave a
             * stale entry whose dvs address a fresh allocation now reuses;
             * purge it or wc_ffl_find would serve the OLD semantics. */
            fslot = wc_ffl_find(sp->draw_data);
            if (fslot)
               memset(fslot, 0, sizeof(*fslot));
            fslot = wc_ffl_find(NULL);	/* a free entry */
            if (fslot) {
               *fslot = cand;
               sp->draw_data->run_linear = wc_ffl_run_linear;
            }
            simple_mtx_unlock(&wc_ffl_mtx);
            if (fslot && wildcat_trace_enabled())
               mesa_logw("wildcat: CPU T&L executor armed for %s "
                         "vertex program (verification pending)\n",
                         sem.lit ? "a lit" : "an attenuated-point");
         }
      }
   }
   return ret;
}

static void
wildcat_delete_vs_state(struct pipe_context *pipe, void *vs)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);

   if (wvr && vs) {
      const struct sp_vertex_shader *sp = vs;
      struct wc_vs_semantics *sem = wc_vs_semantics_find(
         wvr, sp->draw_data ? sp->draw_data->state.tokens : sp->shader.tokens);

      if (sem)
         sem->valid = false;
      if (sp->draw_data) {
         struct wc_ffl *f;

         simple_mtx_lock(&wc_ffl_mtx);
         f = wc_ffl_find(sp->draw_data);
         if (f) {
            sp->draw_data->run_linear = f->orig_run_linear;
            memset(f, 0, sizeof(*f));
         }
         simple_mtx_unlock(&wc_ffl_mtx);
      }
   }
   wildcat_orig_delete_vs_state(pipe, vs);
}

static void (*wildcat_orig_delete_fs_state)(struct pipe_context *, void *);

/*
 * The ONLY place softpipe frees fragment-shader variants is delete_fs_state
 * (sp_state_shader.c walks the shader's whole variant list).  The fs_memo
 * cache keys on variant pointers without ever dereferencing them, so this
 * flush is what makes a recycled allocation unable to false-hit.  Deletions
 * happen at level-load cadence; flushing the whole cache is fine.
 */
static void
wildcat_delete_fs_state(struct pipe_context *pipe, void *fs)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);

   if (wvr) {
      memset(wvr->fs_memo, 0, sizeof(wvr->fs_memo));
      wvr->fs_memo_next = 0;
   }
   wildcat_orig_delete_fs_state(pipe, fs);
}

static bool
wildcat_lighting_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_LIGHTING", true);
   return cached != 0;
}

/* ABI 1.50: WILDCAT_TEXGEN=0 is the same-build A/B for the texgen forms. */
static bool
wildcat_texgen_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_TEXGEN", true);
   return cached != 0;
}

/*
 * ABI 1.80: WILDCAT_TEXGEN_LINEAR=0 keeps a texture coordinate generated from
 * the position (GL_OBJECT_LINEAR / GL_EYE_LINEAR, any texture matrix folded
 * in) in the packer's affine map, and WILDCAT_TEX_MATRIX=0 the texture matrix
 * on a vertex texcoord -- the same-build A/B for each.
 */
static bool
wildcat_texgen_linear_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_TEXGEN_LINEAR", true);
   return cached != 0;
}

static bool
wildcat_tex_matrix_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_TEX_MATRIX", true);
   return cached != 0;
}

/*
 * ABI 1.77: lighting beside texgen (docs/09-geometry-engine.md section
 * 9.16.6), directional lights, in one of two measured forms:
 *   2 (default) the vendor's own state for the pair: light function 0x82
 *     (eye space), the lights as Mesa holds them (eye space), the raw normal
 *     and the real normal matrix the texgen block loads;
 *   1 the lights in eye space, the packer's eye-space normal and an identity
 *     normal matrix -- the anisotropic lighting form beside unlit texgen --
 *     with light function 0x81;
 *   0 refuses the pair (the draw module lights and generates).
 */
static int
wildcat_lit_texgen_mode(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = (int)debug_get_num_option("WILDCAT_LIT_TEXGEN", 2);
   return cached;
}

/* ABI 1.51: WILDCAT_NGON=0 is the same-build A/B for the native n-gons. */
static bool
wildcat_ngon_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_NGON", true);
   return cached != 0;
}

/* Filled quads and quad strips under their own begin headers;
 * WILDCAT_NATIVE_QUADS=0 decomposes them into triangle lists again. */
static bool
wildcat_native_quads_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_NATIVE_QUADS", true);
   return cached != 0;
}

/*
 * Two-sided lighting beyond the single directional light: several lights
 * through the per-face ratio, and positional, attenuated or spot lights
 * (wildcat_vbuf_read_lighting).  WILDCAT_TWO_SIDED_LIGHTS=0 is the A/B: those
 * draws go to the draw module again.
 */
static bool
wildcat_two_sided_lights_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_TWO_SIDED_LIGHTS", true);
   return cached != 0;
}

/*
 * Build the ABI 1.44 lighting state from a lit program's constants.
 *
 * What the engine wants is the vendor's: raw light colours, the material as
 * current attributes, and the products formed on the chip.  Mesa's program
 * carries a raw light colour only for a colour-tracked attribute
 * (GL_COLOR_MATERIAL), and the material x light PRODUCT (STATE_LIGHTPROD)
 * otherwise -- so an untracked attribute is sent as "light = product,
 * material = 1", which the engine multiplies back to the same value.  The
 * scene colour (emission + global ambient x material ambient) goes out the
 * same way: as the emission with the model ambient zero.
 */
static bool
wildcat_vbuf_read_lighting(const struct wc_vs_semantics *sem,
                           const float *c, unsigned nvec4, bool complex_ok,
                           bool fog_eye_form, int texgen_form,
                           struct wc3c_lighting_state *out,
                           float nm_out[9], unsigned *normal_mode,
                           float mv_out[12], float mvi_out[12],
                           bool *pos_eye, const char **why)
{
   unsigned i, n = 0;
   bool amb_tracked = false, dif_tracked = false, spec_tracked = false;
   bool emis_tracked = false;
   /* The isotropic object-space light transform. */
   const float *mv_col[4] = { NULL, NULL, NULL, NULL };
   float mv_s2 = 1.0f;
   bool light_to_object = false;
   bool lv_shape = false, lv_ok = false;
   /*
    * The LIGHTING NORMAL is computed on the CPU when the shader's own
    * normal is not the raw attribute -- GL_NORMALIZE's unit normal, or the
    * eye-space inverse-transpose of an anisotropic modelview.  The engine
    * then dots a normal that already lives in the light table's space, so
    * neither its coarse rsqrt (register 27 bit 0, ~14% off a non-unit
    * normal) nor any space conversion is involved and the result is exactly
    * GL's.  See wc_lit_normal_mode.
    */
   bool cpu_unit = false;
   /* The anisotropic form is in force -- the packer sends EYE-space
    * normals and the engine's matrices stay at identity, so anything that
    * needs the engine's own eye POSITION (a local viewer; positional,
    * attenuated and spot lights are refused where the form is chosen) is
    * wrong here and must refuse. */
   bool eye_cpu_normal = false;
   /*
    * The LOCAL-VIEWER shape, read early because the eye-space form below
    * needs it: a shiny (mat[8]) lit program where some directional light
    * has no half-vector slot -- Mesa computes the half per vertex from the
    * eye position instead of publishing it.
    */
   bool lv_shape_early = sem->mat[8] >= 0;

   if (lv_shape_early) {
      bool any = false;

      for (i = 0; i < WC_VS_SEM_LIGHTS; i++)
         if (sem->light_pos[i] >= 0 && sem->light_half[i] < 0)
            any = true;
      lv_shape_early = any;
   }
   /*
    * ABI 1.52: what the frsq marker means HERE.  sem->normalize is "the
    * program contains an frsq", which a texgen program does anyway -- its
    * eye vector and its sphere denominator are both normalized.  When the
    * texgen reader recognized the program it also recorded the wrap it saw
    * on the NORMAL itself, which is the honest answer; fall back to the
    * marker only for programs it did not recognize.
    */
   const bool gl_normalize = sem->texgen_codes ? sem->texgen_normalize :
                                                 sem->normalize;
#define WC_SLOT(k) (&c[(unsigned)(k) * 4u])
#define WC_HAVE(k) ((k) >= 0 && (unsigned)(k) < nvec4)

   memset(out, 0, sizeof(*out));
   *normal_mode = WC_LIT_N_RAW;
   if (sem->unsupported) {
      *why = "a lighting form outside ABI 1.44 (positional, spot, attenuated "
             "or two-sided lights)";
      return false;
   }
   if (sem->eye_space) {
      /*
       * The vendor's own rule (docs/09-geometry-engine.md section 9.11) -- while the
       * modelview is ISOTROPIC (rotation + uniform scale + translation),
       * transform the lights INTO OBJECT space on the CPU and keep the
       * engine's object-space math; nothing else reaches the hardware.
       * mv_t[j] is COLUMN j of MV (ffvertex loads the TRANSPOSE rows and
       * re-transposes in emit_transpose_matrix_transform_vec4), so
       * obj_dir[i] = dot(mv_t[i].xyz, d), T = mv_t[3].xyz, and
       * obj_pos[i] = dot(mv_t[i].xyz, eye - T) / s^2.
       */
      bool obj_ok = true, have_mv = true;
      unsigned r;
      /*
       * ABI 1.74: under FOG the engine's modelview register carries the
       * real modelview (its fog distance is eye z), so the isotropic trick
       * -- object-space lights with the engine's matrices at identity --
       * is only safe for lights the engine takes as DIRECTIONS.  A
       * position-dependent light (positional, attenuated, spot, local
       * viewer) may read the vertex through that register on the 0x83 /
       * 0x85 rows, which the vendor only ever drives in its eye-space
       * class; so such a draw takes the eye-space-position form below
       * instead, where the handed vertex IS eye-space and the register is
       * the identity -- correct whichever way the routine reads it.
       */
      const bool force_eye = (fog_eye_form &&
         (sem->positional || sem->attenuated || sem->spot ||
          lv_shape_early)) ||
         /* the lit_texgen experiment: the lights stay in eye space */
         texgen_form;

      for (r = 0; r < 4; r++)
         if (sem->mv_t[r] < 0 || !WC_HAVE(sem->mv_t[r]))
            have_mv = false;

      if (force_eye)
         obj_ok = false;
      else if (!have_mv) {
         /*
          * No full MVT: a directional identity-modelview shader still
          * carries the INVTRANS rows (Mesa's eye-space machinery), and
          * object == eye exactly when every captured row IS its identity
          * row -- accept those with no transform, refuse the rest.
          */
         static const float id4[4][4] = {
            { 1.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f, 0.0f },
            { 0.0f, 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 1.0f },
         };
         unsigned k2;

         for (r = 0; r < 4 && obj_ok; r++) {
            const int rows[2] = { sem->mvinv[r], sem->mv_t[r] };

            for (k2 = 0; k2 < 2 && obj_ok; k2++) {
               if (rows[k2] < 0)
                  continue;
               if (!WC_HAVE(rows[k2]) ||
                   memcmp(WC_SLOT(rows[k2]), id4[r], sizeof(id4[r])))
                  obj_ok = false;
            }
         }
      }
      if (have_mv && !force_eye) {
         const float *c0 = WC_SLOT(sem->mv_t[0]);
         const float *c1 = WC_SLOT(sem->mv_t[1]);
         const float *c2 = WC_SLOT(sem->mv_t[2]);
         const float *c3 = WC_SLOT(sem->mv_t[3]);
         float s0 = c0[0]*c0[0] + c0[1]*c0[1] + c0[2]*c0[2];
         float s1 = c1[0]*c1[0] + c1[1]*c1[1] + c1[2]*c1[2];
         float s2 = c2[0]*c2[0] + c2[1]*c2[1] + c2[2]*c2[2];

         if (s0 <= 0.0f ||
             fabsf(s1 - s0) > 1e-4f * s0 || fabsf(s2 - s0) > 1e-4f * s0 ||
             fabsf(c0[0]*c1[0] + c0[1]*c1[1] + c0[2]*c1[2]) > 1e-4f * s0 ||
             fabsf(c0[0]*c2[0] + c0[1]*c2[1] + c0[2]*c2[2]) > 1e-4f * s0 ||
             fabsf(c1[0]*c2[0] + c1[1]*c2[1] + c1[2]*c2[2]) > 1e-4f * s0 ||
             c0[3] != 0.0f || c1[3] != 0.0f || c2[3] != 0.0f ||
             c3[3] != 1.0f)
            obj_ok = false;
         else {
            /*
             * A uniform scale changes the normal's LENGTH in eye space
             * (INVTRANS = R/s): GL then lights with the scaled normal
             * unless GL_RESCALE_NORMAL (the normal_scale slot, which the
             * packer applies) or GL_NORMALIZE corrects it.  Under
             * GL_NORMALIZE (the frsq marker) the length is normalized on
             * both sides -- GL in eye space, the engine by register 27
             * bit 0 -- so a uniform scale is then irrelevant to the
             * normal and only the direction-based transforms below
             * remain, which uniform scale preserves.  A scaled modelview
             * with NEITHER correction stays on the CPU.
             */
            if (fabsf(s0 - 1.0f) > 1e-4f &&
                !WC_HAVE(sem->normal_scale) && !gl_normalize)
               obj_ok = false;
            else {
               mv_col[0] = c0; mv_col[1] = c1; mv_col[2] = c2; mv_col[3] = c3;
               mv_s2 = s0;
               light_to_object = true;
            }
         }
      }
      if (!obj_ok) {
         /*
          * The anisotropic form.  The isotropic trick above cannot
          * work here -- |INVTRANS * N| varies per vertex, so no constant
          * rescale of the light restores it -- but the identity
          * (IT*N) . L_eye == N . (MV^-1 * L_eye) is not what saves it
          * either: what saves it is that the PACKER can produce the
          * shader's own eye-space normal.  Send the lights exactly as
          * Mesa computed them (they are eye-space whenever _NeedEyeCoords,
          * which an anisotropic modelview forces), leave the engine's
          * matrices at identity, and hand it IT*N per vertex.
          *
          * Directional lights with an infinite viewer only: a positional
          * light or a local viewer needs the eye POSITION, which the
          * engine derives from its modelview register -- that is the next
          * rung, and it is refused by name here.
          */
         unsigned r2;
         bool have_it = true;

         for (r2 = 0; r2 < 3; r2++)
            if (sem->mvinv[r2] < 0 || !WC_HAVE(sem->mvinv[r2]))
               have_it = false;
         if (!have_it) {
            *why = "eye-space lighting without the full inverse-transpose";
            return false;
         }
         /* The local viewer is position-dependent too -- the engine
          * puts the viewer at the origin of the space it is handed, which
          * with eye-space positions IS the eye. */
         bool pos_form = sem->positional || sem->attenuated || sem->spot ||
                         lv_shape_early;
         bool unit = gl_normalize;

         if (texgen_form && (pos_form || unit)) {
            *why = "lighting beside texgen with a position-dependent light "
                   "or GL_NORMALIZE (ABI 1.77 takes directional lights)";
            return false;
         }

         if (pos_form) {
            /*
             * A position-dependent light under the eye-space form.
             * The engine takes the light vector from the vertex POSITION it
             * is handed, so the packer hands it the EYE-space position
             * (MV x P) and the engine's transform becomes the projection
             * (hw x MV^-1): light position, attenuation distance and normal
             * then all live in one frame, exactly as GL computes them, and
             * no engine matrix register is involved.  Needs the modelview
             * rows and an exact GL_NORMALIZE reading -- the frsq marker is
             * ambiguous here (see wc_vs_normal_wrap_capture).
             */
            float rinv[9], t[3];
            unsigned r3, c3;

            if (!sem->lit_normal_wrap_known) {
               *why = "a position-dependent light in the eye-space form "
                      "whose GL_NORMALIZE state cannot be read exactly";
               return false;
            }
            for (r2 = 0; r2 < 4; r2++)
               if (sem->mv_t[r2] < 0 || !WC_HAVE(sem->mv_t[r2])) {
                  *why = "a position-dependent light in the eye-space "
                         "form without the modelview rows";
                  return false;
               }
            /*
             * mv_t[j] is COLUMN j of the modelview (ffvertex loads the
             * TRANSPOSE's rows), exactly as the isotropic branch above
             * reads it: mv_t[3] is the TRANSLATION column and each
             * column's .w is the matrix's bottom row, (0, 0, 0, 1) for
             * an affine modelview.  The packer applies mv_out as ROWS
             * (eye[i] = m[i][0..2] . P + m[i][3]), so transpose here.
             * Until ABI 1.74 this branch copied the columns as rows and
             * read the translation out of the bottom row -- right for
             * the pure scales glwclight's anisopos and anisolv arms
             * measured, wrong for any rotation or translation, and it
             * refused every TRANSLATED modelview as "projective"
             * (glwcfog's litpos arm, a glTranslatef, was the first to
             * reach it).
             */
            for (r2 = 0; r2 < 3; r2++)
               if (fabsf(WC_SLOT(sem->mv_t[r2])[3]) > 1e-6f) {
                  *why = "a projective modelview under positional lighting";
                  return false;
               }
            if (fabsf(WC_SLOT(sem->mv_t[3])[3] - 1.0f) > 1e-6f) {
               *why = "a projective modelview under positional lighting";
               return false;
            }
            for (r2 = 0; r2 < 3; r2++) {
               for (c3 = 0; c3 < 4; c3++)
                  mv_out[r2 * 4 + c3] = WC_SLOT(sem->mv_t[c3])[r2];
               t[r2] = WC_SLOT(sem->mv_t[3])[r2];
            }
            /* MV^-1 = [R^-1 | -R^-1 t]; the inverse-transpose rows are
             * R^-1's columns. */
            for (r3 = 0; r3 < 3; r3++)
               for (c3 = 0; c3 < 3; c3++)
                  rinv[r3 * 3 + c3] = WC_SLOT(sem->mvinv[c3])[r3];
            for (r3 = 0; r3 < 3; r3++) {
               mvi_out[r3 * 4 + 0] = rinv[r3 * 3 + 0];
               mvi_out[r3 * 4 + 1] = rinv[r3 * 3 + 1];
               mvi_out[r3 * 4 + 2] = rinv[r3 * 3 + 2];
               mvi_out[r3 * 4 + 3] = -(rinv[r3 * 3 + 0] * t[0] +
                                       rinv[r3 * 3 + 1] * t[1] +
                                       rinv[r3 * 3 + 2] * t[2]);
            }
            unit = sem->lit_normal_normalized;
            *pos_eye = true;
         }
         for (r2 = 0; r2 < 3; r2++) {
            const float *row = WC_SLOT(sem->mvinv[r2]);

            nm_out[r2 * 3 + 0] = row[0];
            nm_out[r2 * 3 + 1] = row[1];
            nm_out[r2 * 3 + 2] = row[2];
         }
         /* GL_RESCALE_NORMAL scales after the transform; fold it in. */
         if (!unit && WC_HAVE(sem->normal_scale)) {
            float sc = WC_SLOT(sem->normal_scale)[0];

            for (r2 = 0; r2 < 9; r2++)
               nm_out[r2] *= sc;
         }
         *normal_mode = unit ? WC_LIT_N_XFORM_UNIT : WC_LIT_N_XFORM;
         light_to_object = false;
         eye_cpu_normal = true;
         /* The vendor's form: the engine transforms the raw normal through
          * the real normal matrix the texgen frame carries. */
         if (texgen_form == 2)
            *normal_mode = WC_LIT_N_RAW;
      }
   }
   if (sem->positional && !complex_ok) {
      *why = "a positional light without the kernel's complex routine class "
             "(ABI 1.48)";
      return false;
   }
   if (sem->attenuated && !complex_ok) {
      *why = "an attenuated light without the kernel's complex routine class "
             "(ABI 1.48)";
      return false;
   }
   if (sem->spot && !complex_ok) {
      *why = "a spot light without the kernel's complex routine class "
             "(ABI 1.48)";
      return false;
   }
   if (sem->two_sided) {
      /* The folded products are factorized into per-face materials: one
       * light by the white-light trick, several by the ratio (both below).
       * Colour material stays exact on the CPU. */
      unsigned nl = 0;

      if (!complex_ok) {
         *why = "two-sided lighting without the kernel's complex routine "
                "class (ABI 1.48)";
         return false;
      }
      for (i = 0; i < WC_VS_SEM_LIGHTS; i++) {
         if (sem->light_pos[i] >= 0 || sem->light_position[i] >= 0)
            nl++;
         if ((sem->light_amb[i] >= 0 || sem->light_dif[i] >= 0 ||
              sem->light_spec[i] >= 0) &&
             !wildcat_two_sided_lights_enabled()) {
            *why = "two-sided lighting with colour material (not factorized)";
            return false;
         }
      }
      if (nl != 1 && !wildcat_two_sided_lights_enabled()) {
         *why = "two-sided lighting with several lights (not factorized)";
         return false;
      }
      if ((sem->positional || sem->attenuated || sem->spot) &&
          !wildcat_two_sided_lights_enabled()) {
         *why = "two-sided lighting beside a positional, attenuated or spot "
                "light (not measured)";
         return false;
      }
   }
   /*
    * The frsq detector cannot tell GL_NORMALIZE from a positional or
    * attenuated shader's per-vertex |VP| normalization, so it means
    * GL_NORMALIZE only when neither form is present; those forms instead
    * arm the engine's own normalize (register 27 bit 0) below, which is
    * exact for unit normals.
    */
   /*
    * The LOCAL-VIEWER shape: a shiny (mat[8]) lit program where some
    * directional light has no half-vector slot -- Mesa computes the half
    * per vertex from the eye position.  The engine's bit-2 form puts the
    * viewer at the OBJECT-space origin, which matches GL exactly only
    * while the modelview carries no translation.
    */
   lv_shape = lv_shape_early;
   /* This was refused under the anisotropic form: the engine's viewer sits
    * at the origin of the space it is handed, and that was object space.
    * The packer hands it EYE-space positions there (*pos_eye), so the origin is the
    * eye and the engine's own half vector is GL's. */
   lv_ok = lv_shape && complex_ok && (!eye_cpu_normal || *pos_eye) &&
           (!light_to_object ||
            (fabsf(mv_col[3][0]) <= 1e-4f &&
             fabsf(mv_col[3][1]) <= 1e-4f &&
             fabsf(mv_col[3][2]) <= 1e-4f));
   if (lv_shape && !lv_ok) {
      *why = eye_cpu_normal ?
             "GL_LIGHT_MODEL_LOCAL_VIEWER under a non-isotropic modelview "
             "without the eye-space position route" :
             "GL_LIGHT_MODEL_LOCAL_VIEWER under a translated modelview (the "
             "engine's viewer sits at the object-space origin)";
      return false;
   }
   /*
    * GL_NORMALIZE.  This used to refuse -- the engine's normalize is a
    * table rsqrt, ~14% off a non-unit normal (docs/09-geometry-engine.md
    * section 9.12).  The
    * packer can produce the unit normal itself, exactly, so the draw stays
    * native and the engine's own normalize is left OFF.  The condition is
    * unchanged: it is what makes the frsq marker mean GL_NORMALIZE rather
    * than the |VP| normalize a positional/attenuated/local-viewer shader
    * emits (the frsq detector cannot tell those apart).
    *
    * Under the eye-space form above the normalize is already folded into
    * the transform, so only the object-space path arms it here.
    */
   if (gl_normalize && !sem->positional && !sem->attenuated &&
       !sem->spot &&
       /* the local-viewer shape's frsq is its eye normalize */
       !lv_ok)
      cpu_unit = true;
   if (cpu_unit && *normal_mode == WC_LIT_N_RAW)
      *normal_mode = WC_LIT_N_UNIT;
   /*
    * Per light: ffvertex_prog.c's get_lightprod() loads STATE_LIGHT (the raw
    * colour) for a component GL_COLOR_MATERIAL tracks from the vertex colour,
    * STATE_LIGHTPROD (light x material, folded by Mesa) otherwise.  The engine
    * multiplies the table's colours by the material registers, so a folded
    * product travels in the light with the material left at 1.
    */
   for (i = 0; i < WC_VS_SEM_LIGHTS; i++) {
      struct wc3c_light *lt;

      int pslot = sem->light_pos[i] >= 0 ? sem->light_pos[i] :
                  sem->light_position[i];
      bool posl = sem->light_pos[i] < 0;

      if (pslot < 0)
         continue;
      if (!WC_HAVE(pslot)) {
         *why = "a lighting constant outside the constant buffer";
         return false;
      }
      lt = &out->lights[n++];
      memcpy(lt->dir, WC_SLOT(pslot), sizeof(lt->dir));
      lt->positional = posl;
      if (WC_HAVE(sem->light_atten[i])) {
         /* (constant, linear, quadratic); .w is the spot exponent. */
         memcpy(lt->atten, WC_SLOT(sem->light_atten[i]), sizeof(lt->atten));
         lt->attenuated = 1;
      }
      if (WC_HAVE(sem->light_spot[i])) {
         /* xyz = the normalized spot direction, w = cos cutoff; the table
          * takes the NEGATED direction (__TC3ValidateLightParameters), the
          * exponent rides the attenuation slot's w. */
         const float *sd = WC_SLOT(sem->light_spot[i]);

         lt->half[0] = -sd[0];
         lt->half[1] = -sd[1];
         lt->half[2] = -sd[2];
         lt->spot_cutoff_cos = sd[3];
         lt->spot_exponent = WC_HAVE(sem->light_atten[i]) ?
            WC_SLOT(sem->light_atten[i])[3] : 0.0f;
         lt->spot = 1;
      }
      if (light_to_object) {
         float s = sqrtf(mv_s2), v[3], o[3];
         unsigned k2;

         if (posl) {
            for (k2 = 0; k2 < 3; k2++)
               v[k2] = lt->dir[k2] - mv_col[3][k2];
            for (k2 = 0; k2 < 3; k2++)
               o[k2] = (mv_col[k2][0]*v[0] + mv_col[k2][1]*v[1] +
                        mv_col[k2][2]*v[2]) / mv_s2;
            memcpy(lt->dir, o, sizeof(o));
            /* GL attenuates by the EYE distance = s x the object distance
             * the engine computes. */
            if (lt->attenuated) {
               lt->atten[1] *= s;
               lt->atten[2] *= mv_s2;
            }
            if (lt->spot) {
               float d;

               for (k2 = 0; k2 < 3; k2++)
                  v[k2] = mv_col[k2][0]*lt->half[0] +
                          mv_col[k2][1]*lt->half[1] +
                          mv_col[k2][2]*lt->half[2];
               d = sqrtf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
               if (d > 0.0f)
                  for (k2 = 0; k2 < 3; k2++)
                     lt->half[k2] = v[k2] / d;
            }
            /* A non-spot positional light's direction words stay the
             * negated DEFAULT spot direction: the -2.0 cutoff disables
             * them (E3). */
         } else {
            float d;

            for (k2 = 0; k2 < 3; k2++)
               o[k2] = mv_col[k2][0]*lt->dir[0] + mv_col[k2][1]*lt->dir[1] +
                       mv_col[k2][2]*lt->dir[2];
            d = sqrtf(o[0]*o[0] + o[1]*o[1] + o[2]*o[2]);
            if (d > 0.0f)
               for (k2 = 0; k2 < 3; k2++)
                  lt->dir[k2] = o[k2] / d;
            for (k2 = 0; k2 < 3; k2++)
               o[k2] = mv_col[k2][0]*lt->half[0] + mv_col[k2][1]*lt->half[1] +
                       mv_col[k2][2]*lt->half[2];
            d = sqrtf(o[0]*o[0] + o[1]*o[1] + o[2]*o[2]);
            if (d > 0.0f)
               for (k2 = 0; k2 < 3; k2++)
                  lt->half[k2] = o[k2] / d;
         }
      }
      if (posl) {
         /* The table's direction words carry the negated spot direction;
          * (0,0,1) is the GL default. */
         lt->half[0] = 0.0f;
         lt->half[1] = 0.0f;
         lt->half[2] = 1.0f;
      } else if (WC_HAVE(sem->light_half[i])) {
         memcpy(lt->half, WC_SLOT(sem->light_half[i]), sizeof(lt->half));
      } else if (sem->mat[8] >= 0) {
         /*
          * A SHINY directional light without a half-vector slot is the
          * LOCAL-VIEWER shape: Mesa computes the half per vertex from the
          * eye position instead of publishing it.  Substituting the
          * direction would silently mis-light the specular -- shielded by
          * the eye-space refusal until ABI 1.48 started accepting
          * identity/isotropic eye-space shapes, so refuse it by name.
          * WILDCAT_X_LV (bring-up switch): send the INFINITE-viewer half
          * as the table placeholder, arm register 27 bit 2 + the 0x85 row,
          * and let the engine compute the real one.
          */
         if (lv_ok) {
            float h[3] = { lt->dir[0], lt->dir[1], lt->dir[2] + 1.0f };
            float d2 = sqrtf(h[0]*h[0] + h[1]*h[1] + h[2]*h[2]);

            if (d2 > 0.0f) {
               lt->half[0] = h[0] / d2;
               lt->half[1] = h[1] / d2;
               lt->half[2] = h[2] / d2;
            }
            out->local_viewer = 1;
         } else {
            *why = "GL_LIGHT_MODEL_LOCAL_VIEWER (the per-vertex half vector "
                   "is not in this modelview's reach)";
            return false;
         }
      } else {
         /* Shininess 0: Mesa omits the half vector because (N.H)^0 is 1, and
          * so does the engine, so the direction itself serves. */
         memcpy(lt->half, lt->dir, sizeof(lt->half));
      }
      if (WC_HAVE(sem->light_amb[i])) {
         memcpy(lt->ambient, WC_SLOT(sem->light_amb[i]), sizeof(lt->ambient));
         amb_tracked = true;
      } else if (WC_HAVE(sem->prod_amb[i])) {
         memcpy(lt->ambient, WC_SLOT(sem->prod_amb[i]), sizeof(lt->ambient));
      }
      if (WC_HAVE(sem->light_dif[i])) {
         memcpy(lt->diffuse, WC_SLOT(sem->light_dif[i]), sizeof(lt->diffuse));
         dif_tracked = true;
      } else if (WC_HAVE(sem->prod_dif[i])) {
         memcpy(lt->diffuse, WC_SLOT(sem->prod_dif[i]), sizeof(lt->diffuse));
      }
      if (WC_HAVE(sem->light_spec[i])) {
         memcpy(lt->specular, WC_SLOT(sem->light_spec[i]), sizeof(lt->specular));
         spec_tracked = true;
      } else if (WC_HAVE(sem->prod_spec[i])) {
         memcpy(lt->specular, WC_SLOT(sem->prod_spec[i]), sizeof(lt->specular));
      }
   }
   if (!n) {
      *why = "lighting with no enabled light (the vendor's selector 2 is not "
             "in ABI 1.44)";
      return false;
   }
   /*
    * __TC3ValidateFunctions moves `dwActiveLightCount != 1` to the complex
    * routine class (0x20 / 0x22), which this driver cannot drive yet (docs/09-geometry-engine.md
    * section 9).  The single-light routines 0x12 / 0x13 read one light: a
    * two-light table sent to them lit light 0 only (glwclight twolights
    * measured 153/25/76 for 153/128/77), so the draw goes to the CPU.
    */
   if (n != 1 && !complex_ok) {
      *why = "two or more lights without the kernel's complex routine class "
             "(ABI 1.48)";
      return false;
   }
   out->enabled = 1;
   out->count = n;
   /* ABI 1.48: the positional/attenuated forms arm the engine's normalize
    * (register 27 bit 0) -- an exact identity for unit normals, and the
    * guard that keeps a GL_NORMALIZE the frsq detector cannot see beside
    * these forms from mis-lighting. */
   if ((sem->positional || sem->attenuated || sem->spot ||
        out->local_viewer) &&
       /* Under the CPU-normal form the packer's normal is final;
        * the engine's rsqrt would re-scale a deliberately non-unit one. */
       !eye_cpu_normal)
      out->normalize = 1;


   /*
    * The material registers: 1 where the light colour carries the product
    * or the vertex colour is tracked (the register is then ignored), the
    * raw STATE_MATERIAL uniform otherwise.
    */
   for (i = 0; i < 3; i++) {
      out->ambient[i] = 1.0f;
      out->diffuse[i] = 1.0f;
      out->specular[i] = 1.0f;
   }
   out->diffuse[3] = 1.0f;
   if (!amb_tracked && WC_HAVE(sem->mat[MAT_ATTRIB_FRONT_AMBIENT]))
      memcpy(out->ambient, WC_SLOT(sem->mat[MAT_ATTRIB_FRONT_AMBIENT]),
             sizeof(out->ambient));
   if (!dif_tracked && WC_HAVE(sem->mat[MAT_ATTRIB_FRONT_DIFFUSE]))
      memcpy(out->diffuse, WC_SLOT(sem->mat[MAT_ATTRIB_FRONT_DIFFUSE]),
             sizeof(out->diffuse));
   if (!spec_tracked && WC_HAVE(sem->mat[MAT_ATTRIB_FRONT_SPECULAR]))
      memcpy(out->specular, WC_SLOT(sem->mat[MAT_ATTRIB_FRONT_SPECULAR]),
             sizeof(out->specular));
   /* Omitted by Mesa when it is 0 -- and (N.H)^0 is 1 on the engine as in
    * Mesa's degenerate LIT, so 0 is the right thing to send then. */
   if (WC_HAVE(sem->mat[MAT_ATTRIB_FRONT_SHININESS]))
      out->shininess = WC_SLOT(sem->mat[MAT_ATTRIB_FRONT_SHININESS])[0];
   /*
    * The scene colour.  Mesa's get_scenecolor() precomputes emission +
    * global ambient x material ambient into STATE_LIGHTMODEL_SCENECOLOR when
    * neither is colour-tracked; that sum is exactly the engine's emission
    * register (added as it is), with the model ambient left at 0 so the
    * engine's own scene-ambient term (registers 46..48 x the ambient
    * register) adds nothing beyond the per-light products.  When ambient or
    * emission is tracked the shader builds it from STATE_LIGHTMODEL_AMBIENT,
    * the untracked material uniform and the vertex colour.
    */
   if (WC_HAVE(sem->model_ambient)) {
      memcpy(out->model_ambient, WC_SLOT(sem->model_ambient),
             sizeof(out->model_ambient));
      if (WC_HAVE(sem->mat[MAT_ATTRIB_FRONT_EMISSION]))
         memcpy(out->emission, WC_SLOT(sem->mat[MAT_ATTRIB_FRONT_EMISSION]),
                sizeof(out->emission));
      else
         emis_tracked = true;
   } else if (WC_HAVE(sem->scenecolor)) {
      memcpy(out->emission, WC_SLOT(sem->scenecolor), sizeof(out->emission));
   }
   /*
    * ABI 1.48: the two-sided WHITE-LIGHT factorization.  The per-face
    * folded products cannot ride the shared light table, so the light
    * colours become 1 and the products move into the per-face material
    * registers: front = LIGHTPROD front, back = LIGHTPROD back, the
    * per-face scenecolors in the emission registers, the scene-ambient
    * register pinned to 1 (model ambient 0, one light ambient 1).
    */
   if (sem->two_sided && (amb_tracked || dif_tracked || spec_tracked ||
                          emis_tracked)) {
      /*
       * Two-sided COLOUR MATERIAL.  ffvertex_prog's get_lightprod() loads
       * the RAW light colour for a term the vertex colour tracks on a
       * face, and that face's product otherwise -- so a term tracked on
       * either face puts its raw colour in the table, each face that
       * tracks it gets its __TCColorMaterial@002211f4 bit (front = the
       * mode bit, back = the bit doubled), and a face that does not keeps
       * its product as the material "product / raw light", one ratio for
       * every light.  A term no face tracks takes the ratio form below's
       * rule (lights = front products).  The model ambient register is
       * shared: a face whose scene colour Mesa folded keeps it as the
       * emission minus what that register adds back.
       */
      static const unsigned terms = 3;
      static const uint32_t bits[3] = { 0x01u, 0x04u, 0x10u };
      uint32_t mask = 0;
      bool amb_raw = false;
      unsigned f;

      for (unsigned t = 0; t < terms; t++) {
         const int *raw = t == 0 ? sem->light_amb :
                          t == 1 ? sem->light_dif : sem->light_spec;
         const int *fp = t == 0 ? sem->prod_amb :
                         t == 1 ? sem->prod_dif : sem->prod_spec;
         const int *bp = t == 0 ? sem->prod_amb_b :
                         t == 1 ? sem->prod_dif_b : sem->prod_spec_b;
         float *fm = t == 0 ? out->ambient :
                     t == 1 ? out->diffuse : out->specular;
         float *bm = t == 0 ? out->back_ambient :
                     t == 1 ? out->back_diffuse : out->back_specular;
         bool has_raw = false, has_f = false, has_b = false;

         for (i = 0; i < WC_VS_SEM_LIGHTS; i++) {
            if (sem->light_pos[i] < 0 && sem->light_position[i] < 0)
               continue;
            has_raw |= WC_HAVE(raw[i]);
            has_f |= WC_HAVE(fp[i]);
            has_b |= WC_HAVE(bp[i]);
         }
         if (has_raw) {
            if (!has_f)
               mask |= bits[t];
            if (!has_b)
               mask |= bits[t] << 1;
         }
         if (t == 0)
            amb_raw = has_raw;
         for (unsigned ch = 0; ch < 3; ch++) {
            float lmax = 0.0f, fref = 0.0f, bref = 0.0f;
            bool use_back = false;
            unsigned k = 0;

            /* The light colours, and the light the ratios are read at. */
            for (i = 0; i < WC_VS_SEM_LIGHTS; i++) {
               const float r = WC_HAVE(raw[i]) ? WC_SLOT(raw[i])[ch] : 0.0f;
               const float fv = WC_HAVE(fp[i]) ? WC_SLOT(fp[i])[ch] : 0.0f;
               const float bv = WC_HAVE(bp[i]) ? WC_SLOT(bp[i])[ch] : 0.0f;
               const float l = has_raw ? r : fv;

               if (sem->light_pos[i] < 0 && sem->light_position[i] < 0)
                  continue;
               if (fabsf(l) > fabsf(lmax)) {
                  lmax = l;
                  fref = fv;
                  bref = bv;
               }
            }
            if (!has_raw && lmax == 0.0f) {
               /* No front product in this channel: the lights carry the
                * back ones (materials 0 and 1), as in the ratio form. */
               use_back = true;
               for (i = 0; i < WC_VS_SEM_LIGHTS; i++) {
                  const float bv = WC_HAVE(bp[i]) ? WC_SLOT(bp[i])[ch] : 0.0f;

                  if (sem->light_pos[i] < 0 && sem->light_position[i] < 0)
                     continue;
                  if (fabsf(bv) > fabsf(lmax)) {
                     lmax = bv;
                     bref = bv;
                  }
               }
               fref = 0.0f;
            }
            if (has_raw) {
               fm[ch] = !has_f ? 1.0f : lmax != 0.0f ? fref / lmax : 0.0f;
               bm[ch] = !has_b ? 1.0f : lmax != 0.0f ? bref / lmax : 0.0f;
            } else if (use_back) {
               fm[ch] = 0.0f;
               bm[ch] = lmax != 0.0f ? 1.0f : 0.0f;
            } else {
               fm[ch] = 1.0f;
               bm[ch] = bref / lmax;
            }
            for (i = 0; i < WC_VS_SEM_LIGHTS; i++) {
               const float r = WC_HAVE(raw[i]) ? WC_SLOT(raw[i])[ch] : 0.0f;
               const float fv = WC_HAVE(fp[i]) ? WC_SLOT(fp[i])[ch] : 0.0f;
               const float bv = WC_HAVE(bp[i]) ? WC_SLOT(bp[i])[ch] : 0.0f;
               struct wc3c_light *lt;
               float *lc, l;

               if (sem->light_pos[i] < 0 && sem->light_position[i] < 0)
                  continue;
               lt = &out->lights[k++];
               lc = t == 0 ? lt->ambient : t == 1 ? lt->diffuse :
                    lt->specular;
               l = has_raw ? r : use_back ? bv : fv;
               lc[ch] = l;
               /* Every untracked face's products must come back. */
               if (((!has_raw || has_f) &&
                    fabsf(l * fm[ch] - fv) > 1e-5f * (1.0f + fabsf(fv))) ||
                   ((!has_raw || has_b) &&
                    fabsf(l * bm[ch] - bv) > 1e-5f * (1.0f + fabsf(bv)))) {
                  *why = "two-sided products no per-face material ratio "
                         "expresses";
                  return false;
               }
            }
         }
      }
      /*
       * The emission and the shared model ambient, per face.  The model
       * ambient register multiplies each face's AMBIENT material register,
       * which is the true material only where the ambient term carries raw
       * light colours (some face tracks it).  Otherwise the register stays
       * 0 and each face's emission carries its whole scene colour: Mesa's
       * folded one, or emission + model ambient x the material ambient
       * where the program builds it (a face that tracks another term).
       * Measured: glwclight twosidedcm, GL_DIFFUSE on one face.
       */
      for (i = 0; i < 3; i++)
         out->model_ambient[i] = amb_raw && WC_HAVE(sem->model_ambient) ?
            WC_SLOT(sem->model_ambient)[i] : 0.0f;
      for (f = 0; f < 2; f++) {
         const int scene = f ? sem->scenecolor_b : sem->scenecolor;
         const int emis = sem->mat[f ? MAT_ATTRIB_BACK_EMISSION :
                                       MAT_ATTRIB_FRONT_EMISSION];
         const int mamb = sem->mat[f ? MAT_ATTRIB_BACK_AMBIENT :
                                       MAT_ATTRIB_FRONT_AMBIENT];
         const float *ma = f ? out->back_ambient : out->ambient;
         float *em = f ? out->back_emission : out->emission;

         if (WC_HAVE(scene)) {
            for (i = 0; i < 3; i++)
               em[i] = WC_SLOT(scene)[i] - out->model_ambient[i] * ma[i];
         } else if (WC_HAVE(emis) && amb_raw) {
            memcpy(em, WC_SLOT(emis), 3 * sizeof(float));
         } else if (WC_HAVE(emis) && WC_HAVE(mamb) &&
                    WC_HAVE(sem->model_ambient)) {
            for (i = 0; i < 3; i++)
               em[i] = WC_SLOT(emis)[i] +
                       WC_SLOT(sem->model_ambient)[i] * WC_SLOT(mamb)[i];
         } else {
            *why = "two-sided GL_EMISSION colour material (not measured)";
            return false;
         }
      }
      out->diffuse[3] = 1.0f;
      out->back_diffuse[3] = 1.0f;
      out->shininess = (sem->mat[8] >= 0 && WC_HAVE(sem->mat[8])) ?
         WC_SLOT(sem->mat[8])[0] : 0.0f;
      out->back_shininess = (sem->mat[9] >= 0 && WC_HAVE(sem->mat[9])) ?
         WC_SLOT(sem->mat[9])[0] : 0.0f;
      out->two_sided = 1;
      if (!wc3c_color_material_mask_valid(mask)) {
         *why = "a colour-material selection the vendor cannot produce";
         return false;
      }
      out->color_material_mask = mask;
      if (getenv("WILDCAT_LIGHT_DEBUG")) {
         fprintf(stderr, "wildcat: two-sided colour material: mask 0x%02x, "
                 "model ambient %g %g %g\n", mask, out->model_ambient[0],
                 out->model_ambient[1], out->model_ambient[2]);
         for (f = 0; f < n; f++)
            fprintf(stderr, "  light %u amb %g %g %g dif %g %g %g spec %g %g %g\n", f,
                    out->lights[f].ambient[0], out->lights[f].ambient[1],
                    out->lights[f].ambient[2], out->lights[f].diffuse[0],
                    out->lights[f].diffuse[1], out->lights[f].diffuse[2],
                    out->lights[f].specular[0], out->lights[f].specular[1],
                    out->lights[f].specular[2]);
         fprintf(stderr, "  front amb %g %g %g dif %g %g %g spec %g %g %g em %g %g %g\n",
                 out->ambient[0], out->ambient[1], out->ambient[2],
                 out->diffuse[0], out->diffuse[1], out->diffuse[2],
                 out->specular[0], out->specular[1], out->specular[2],
                 out->emission[0], out->emission[1], out->emission[2]);
         fprintf(stderr, "  back  amb %g %g %g dif %g %g %g spec %g %g %g em %g %g %g\n",
                 out->back_ambient[0], out->back_ambient[1], out->back_ambient[2],
                 out->back_diffuse[0], out->back_diffuse[1], out->back_diffuse[2],
                 out->back_specular[0], out->back_specular[1], out->back_specular[2],
                 out->back_emission[0], out->back_emission[1], out->back_emission[2]);
         fprintf(stderr, "  slots: model_ambient %d scenecolor %d/%d mat amb %d/%d emis %d/%d\n",
                 sem->model_ambient, sem->scenecolor, sem->scenecolor_b,
                 sem->mat[MAT_ATTRIB_FRONT_AMBIENT], sem->mat[MAT_ATTRIB_BACK_AMBIENT],
                 sem->mat[MAT_ATTRIB_FRONT_EMISSION], sem->mat[MAT_ATTRIB_BACK_EMISSION]);
      }
      return true;
   } else if (sem->two_sided && n > 1) {
      /*
       * The RATIO factorization, for several lights.  Each product is
       * light x material, so per channel the front and back products of
       * every light stand in one ratio, the back material over the front
       * one.  The light then carries its FRONT product, the front material
       * register is 1 and the back one the ratio -- or, in a channel where
       * every front product is zero, the light carries the back product
       * with materials 0 and 1.  Products that do not stand in one ratio
       * cannot come from GL; they are refused rather than approximated.
       */
      static const unsigned terms = 3;

      for (unsigned t = 0; t < terms; t++) {
         const int *fp = t == 0 ? sem->prod_amb :
                         t == 1 ? sem->prod_dif : sem->prod_spec;
         const int *bp = t == 0 ? sem->prod_amb_b :
                         t == 1 ? sem->prod_dif_b : sem->prod_spec_b;
         float *fm = t == 0 ? out->ambient :
                     t == 1 ? out->diffuse : out->specular;
         float *bm = t == 0 ? out->back_ambient :
                     t == 1 ? out->back_diffuse : out->back_specular;

         for (unsigned ch = 0; ch < 3; ch++) {
            float rf = 0.0f, rb = 0.0f, ob = 0.0f;
            bool use_back;
            unsigned k = 0;

            for (i = 0; i < WC_VS_SEM_LIGHTS; i++) {
               const float f = WC_HAVE(fp[i]) ? WC_SLOT(fp[i])[ch] : 0.0f;
               const float b = WC_HAVE(bp[i]) ? WC_SLOT(bp[i])[ch] : 0.0f;

               if (sem->light_pos[i] < 0 && sem->light_position[i] < 0)
                  continue;
               if (fabsf(f) > fabsf(rf)) {
                  rf = f;
                  rb = b;
               }
               if (fabsf(b) > fabsf(ob))
                  ob = b;
            }
            use_back = rf == 0.0f;
            fm[ch] = use_back ? 0.0f : 1.0f;
            bm[ch] = use_back ? (ob != 0.0f ? 1.0f : 0.0f) : rb / rf;
            for (i = 0; i < WC_VS_SEM_LIGHTS; i++) {
               const float f = WC_HAVE(fp[i]) ? WC_SLOT(fp[i])[ch] : 0.0f;
               const float b = WC_HAVE(bp[i]) ? WC_SLOT(bp[i])[ch] : 0.0f;
               struct wc3c_light *lt;
               float *lc, l;

               if (sem->light_pos[i] < 0 && sem->light_position[i] < 0)
                  continue;
               lt = &out->lights[k++];
               lc = t == 0 ? lt->ambient : t == 1 ? lt->diffuse :
                    lt->specular;
               l = use_back ? b : f;
               lc[ch] = l;
               if (fabsf(l * fm[ch] - f) > 1e-5f * (1.0f + fabsf(f)) ||
                   fabsf(l * bm[ch] - b) > 1e-5f * (1.0f + fabsf(b))) {
                  *why = "two-sided products no per-face material ratio "
                         "expresses";
                  return false;
               }
            }
         }
      }
      for (i = 0; i < 3; i++) {
         out->model_ambient[i] = 0.0f;
         out->emission[i] = WC_HAVE(sem->scenecolor) ?
            WC_SLOT(sem->scenecolor)[i] : 0.0f;
         out->back_emission[i] = WC_HAVE(sem->scenecolor_b) ?
            WC_SLOT(sem->scenecolor_b)[i] : 0.0f;
      }
      out->diffuse[3] = 1.0f;
      out->back_diffuse[3] = 1.0f;
      out->shininess = (sem->mat[8] >= 0 && WC_HAVE(sem->mat[8])) ?
         WC_SLOT(sem->mat[8])[0] : 0.0f;
      out->back_shininess = (sem->mat[9] >= 0 && WC_HAVE(sem->mat[9])) ?
         WC_SLOT(sem->mat[9])[0] : 0.0f;
      out->color_material_mask = 0;
      out->two_sided = 1;
   } else if (sem->two_sided) {
      struct wc3c_light *lt0 = &out->lights[0];

      for (i = 0; i < 3; i++) {
         lt0->ambient[i] = 1.0f;
         lt0->diffuse[i] = 1.0f;
         lt0->specular[i] = 1.0f;
         out->model_ambient[i] = 0.0f;
         out->ambient[i] = WC_HAVE(sem->prod_amb[0]) ?
            WC_SLOT(sem->prod_amb[0])[i] : 0.0f;
         out->diffuse[i] = WC_HAVE(sem->prod_dif[0]) ?
            WC_SLOT(sem->prod_dif[0])[i] : 0.0f;
         out->specular[i] = WC_HAVE(sem->prod_spec[0]) ?
            WC_SLOT(sem->prod_spec[0])[i] : 0.0f;
         out->emission[i] = WC_HAVE(sem->scenecolor) ?
            WC_SLOT(sem->scenecolor)[i] : 0.0f;
         out->back_ambient[i] = WC_HAVE(sem->prod_amb_b[0]) ?
            WC_SLOT(sem->prod_amb_b[0])[i] : 0.0f;
         out->back_diffuse[i] = WC_HAVE(sem->prod_dif_b[0]) ?
            WC_SLOT(sem->prod_dif_b[0])[i] : 0.0f;
         out->back_specular[i] = WC_HAVE(sem->prod_spec_b[0]) ?
            WC_SLOT(sem->prod_spec_b[0])[i] : 0.0f;
         out->back_emission[i] = WC_HAVE(sem->scenecolor_b) ?
            WC_SLOT(sem->scenecolor_b)[i] : 0.0f;
      }
      out->diffuse[3] = 1.0f;
      out->back_diffuse[3] = 1.0f;
      out->shininess = (sem->mat[8] >= 0 && WC_HAVE(sem->mat[8])) ?
         WC_SLOT(sem->mat[8])[0] : 0.0f;
      out->back_shininess = (sem->mat[9] >= 0 && WC_HAVE(sem->mat[9])) ?
         WC_SLOT(sem->mat[9])[0] : 0.0f;
      out->color_material_mask = 0;
      out->two_sided = 1;
   }
   if (getenv("WILDCAT_LIGHT_DEBUG")) {
      static const char *const mat_names[10] = {
         "front amb", "back amb", "front dif", "back dif", "front spec",
         "back spec", "front emis", "back emis", "front shin", "back shin" };
      fprintf(stderr, "wildcat: lighting reader: %u vec4 in the constant buffer, "
              "%u lights, tracked amb %d dif %d spec %d emis %d\n",
              nvec4, n, amb_tracked, dif_tracked, spec_tracked, emis_tracked);
#define WC_SHOW(name, k) do { \
      if (WC_HAVE(k)) \
         fprintf(stderr, "  %-22s slot %3d = %g %g %g %g\n", name, (int)(k), \
                 WC_SLOT(k)[0], WC_SLOT(k)[1], WC_SLOT(k)[2], WC_SLOT(k)[3]); \
      else \
         fprintf(stderr, "  %-22s absent (%d)\n", name, (int)(k)); \
   } while (0)
      for (i = 0; i < WC_VS_SEM_LIGHTS; i++) {
         if (sem->light_pos[i] < 0)
            continue;
         WC_SHOW("light pos", sem->light_pos[i]);
         WC_SHOW("light half", sem->light_half[i]);
         WC_SHOW("light amb", sem->light_amb[i]);
         WC_SHOW("light dif", sem->light_dif[i]);
         WC_SHOW("light spec", sem->light_spec[i]);
         WC_SHOW("prod amb", sem->prod_amb[i]);
         WC_SHOW("prod dif", sem->prod_dif[i]);
         WC_SHOW("prod spec", sem->prod_spec[i]);
         WC_SHOW("prod amb BACK", sem->prod_amb_b[i]);
         WC_SHOW("prod dif BACK", sem->prod_dif_b[i]);
         WC_SHOW("prod spec BACK", sem->prod_spec_b[i]);
      }
      for (i = 0; i < 10; i++)
         WC_SHOW(mat_names[i], sem->mat[i]);
      WC_SHOW("model ambient", sem->model_ambient);
      WC_SHOW("scenecolor", sem->scenecolor);
      WC_SHOW("current normal", sem->cur_normal);
      WC_SHOW("current colour", sem->cur_color);
      WC_SHOW("normal scale", sem->normal_scale);
      for (i = 0; i < 4; i++) {
         WC_SHOW("mv_t row", sem->mv_t[i]);
         WC_SHOW("mvinv row", sem->mvinv[i]);
      }
      fprintf(stderr, "  eye_space %d\n", sem->eye_space);
#undef WC_SHOW
   }
   /* __TCColorMaterial's mask: 0x01 ambient, 0x04 diffuse, 0x10 specular
    * (GL_SPECULAR 0x1202), 0x40 emission (GL_EMISSION 0x1600); both faces. */
   out->color_material_mask = (amb_tracked ? 0x03u : 0u) |
                              (dif_tracked ? 0x0cu : 0u) |
                              (spec_tracked ? 0x30u : 0u) |
                              (emis_tracked ? 0xc0u : 0u);
   if (!wc3c_color_material_mask_valid(out->color_material_mask)) {
      *why = "a colour-material selection the vendor cannot produce";
      return false;
   }
   return true;
#undef WC_SLOT
#undef WC_HAVE
}

static bool
wildcat_hwtl_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_HWTL", true) ? 1 : 0;
   return cached != 0;
}

/*
 * Deterministic, and never 0 or 1 -- a check vertex must not accidentally
 * coincide with a basis vertex.  Set 0 spreads over several magnitudes and both
 * signs; set 1 stays strictly inside (0,1) for the clamped colour outputs.
 */
static float
wc_hwtl_check_value(unsigned set, unsigned v, unsigned k, unsigned j)
{
   static const float wide[12] = {
      0.37f, -0.61f, 2.13f, -0.29f, 1.07f, -1.93f,
      0.53f, -0.17f, 3.31f, -0.71f, 0.83f, -2.47f,
   };
   static const float unit[12] = {
      0.37f, 0.61f, 0.13f, 0.79f, 0.07f, 0.93f,
      0.53f, 0.17f, 0.31f, 0.71f, 0.83f, 0.47f,
   };
   unsigned i = (v * 7u + k * 4u + j) % 12u;

   if (set)
      return unit[i];
   return wide[i] * (1.0f + 0.25f * (float)v);
}

/*
 * Run the bound vertex shader on the probe set and recover, for `slot`, the
 * affine map from the inputs.  Returns false when the output is not affine in
 * at most one input, or when the recovered map does not reproduce the shader on
 * the check vertices.
 */
static bool
wc_hwtl_extract(const struct wildcat_vbuf_render *wvr, unsigned nin,
                unsigned slot, unsigned check_set, struct wc_hwtl_slot *out,
                float a2[4][4])
{
   float ak[WC_HWTL_MAX_IN][4][4];
   const float *bias = wvr->hwtl_out[0][slot];
   unsigned k, i, j, v, nonzero = 0, first = 0, last = 0;

   for (i = 0; i < 4; i++)
      out->bias[i] = bias[i];

   for (k = 0; k < nin; k++) {
      bool any = false;

      for (j = 0; j < 4; j++) {
         const float *o = wvr->hwtl_out[1u + k * 4u + j][slot];

         for (i = 0; i < 4; i++) {
            ak[k][i][j] = o[i] - bias[i];
            if (ak[k][i][j] != 0.0f)
               any = true;
         }
      }
      if (any) {
         if (!nonzero)
            first = k;
         nonzero++;
         last = k;
      }
   }
   /* One input, or two for the texgen shape; the caller refuses `two` where
    * the hardware layout cannot take it (position, colour). */
   if (nonzero > 2)
      return false;

   /*
    * Verify.  This is what turns "the shader looked like a transform" into
    * "the recovered matrix reproduces the shader": a shader with a divide, a
    * normalise or any lighting term fails here and falls back.
    */
   for (v = 0; v < WC_HWTL_CHECKS; v++) {
      const unsigned pv = 1u + 4u * nin + check_set * WC_HWTL_CHECKS + v;
      const float *o = wvr->hwtl_out[pv][slot];

      for (i = 0; i < 4; i++) {
         float pred = bias[i], scale = fabsf(bias[i]);

         for (k = 0; k < nin; k++)
            for (j = 0; j < 4; j++) {
               float term = ak[k][i][j] * wvr->hwtl_in[pv][k][j];

               pred += term;
               scale += fabsf(term);
            }
         if (!(fabsf(pred - o[i]) <= 1e-4f * (scale + 1.0f)))
            return false;
      }
   }

   out->present = true;
   out->linear = nonzero != 0;
   out->src = first;
   out->two = nonzero == 2;
   out->src2 = (uint8_t)last;
   if (out->linear)
      memcpy(out->a, ak[first], sizeof(out->a));
   else
      memset(out->a, 0, sizeof(out->a));
   if (a2) {
      if (out->two)
         memcpy(a2, ak[last], sizeof(ak[last]));
      else
         memset(a2, 0, sizeof(ak[last]));
   }
   return true;
}

/* FNV-1a over the constant buffer.  Bounded: a fixed-function vertex program's
 * parameter list is a handful of vec4s, and anything larger is not this
 * driver's shape, so it simply does not get memoised. */
#define WC_HWTL_MAX_CONST_BYTES 4096u

static uint32_t
wc_hwtl_hash(const void *p, unsigned n)
{
   const uint8_t *b = p;
   uint32_t h = 2166136261u;
   unsigned i;

   for (i = 0; i < n; i++) {
      h ^= b[i];
      h *= 16777619u;
   }
   return h;
}

/*
 * Run the probe set through the bound vertex shader.  Returns the number of
 * shader inputs, or 0 when the shader cannot be probed at all.
 */
static unsigned
wc_hwtl_run_probe(struct wildcat_vbuf_render *wvr)
{
   struct draw_context *draw = wvr->softpipe->draw;
   struct draw_vertex_shader *dvs = draw ? draw->vs.vertex_shader : NULL;
   unsigned nin, nout, np, k, j, v;

   if (!dvs || !dvs->run_linear || !dvs->prepare)
      return 0;
   /* vs_exec_run_linear is the interpreter back end and asserts the JIT is
    * not in use; with a JIT there would be nothing to gain here anyway. */
   if (draw->llvm)
      return 0;
   nin = dvs->info.num_inputs;
   nout = dvs->info.num_outputs;
   if (!nin || nin > WC_HWTL_MAX_IN || !nout || nout > WC_HWTL_MAX_OUT)
      return 0;
   if (dvs->info.uses_instanceid || dvs->info.uses_vertexid ||
       dvs->info.uses_vertexid_nobase || dvs->info.uses_basevertex)
      return 0;

   np = 1u + 4u * nin + WC_HWTL_CHECK_SETS * WC_HWTL_CHECKS;
   memset(wvr->hwtl_in, 0, (size_t)np * sizeof(wvr->hwtl_in[0]));
   for (k = 0; k < nin; k++)
      for (j = 0; j < 4; j++)
         wvr->hwtl_in[1u + k * 4u + j][k][j] = 1.0f;
   for (v = 0; v < WC_HWTL_CHECK_SETS * WC_HWTL_CHECKS; v++)
      for (k = 0; k < nin; k++)
         for (j = 0; j < 4; j++)
            wvr->hwtl_in[1u + 4u * nin + v][k][j] =
               wc_hwtl_check_value(v / WC_HWTL_CHECKS, v % WC_HWTL_CHECKS, k, j);

   dvs->prepare(dvs, draw);
   dvs->run_linear(WC_DRAW_RUN_LINEAR_CTX_ARG dvs, (const float (*)[4])wvr->hwtl_in[0],
                   (float (*)[4])wvr->hwtl_out[0],
                   draw->pt.user.constants[MESA_SHADER_VERTEX], np,
                   sizeof(wvr->hwtl_in[0]), sizeof(wvr->hwtl_out[0]), NULL);

   /* A shader that produced a NaN or an infinity on the all-zero vertex would
    * make every comparison below succeed vacuously.  The one recognized-texgen
    * output is exempt: its NaN on the zero vertex is structural (a divide by
    * |eye| = 0), the affine machinery never believes that slot anyway, and
    * the texgen verify runs its own finite-aware comparison. */
   for (v = 0; v < np; v++)
      for (k = 0; k < nout; k++) {
         if ((int)k == wvr->hwtl_nan_ok_slot)
            continue;
         for (j = 0; j < 4; j++)
            if (!isfinite(wvr->hwtl_out[v][k][j]))
               return 0;
      }
   return nin;
}

/*
 * ABI 1.50: extract the texgen matrices from the constant buffer and verify
 * the whole decision against the interpreter's own answers on the probe's
 * check vertices.  Returns the packed function codes (sem->texgen_codes) on
 * success and 0 on any failure; fills the row-major inverse-transpose (the
 * GL_RESCALE_NORMAL factor folded in), the modelview in stream order, and
 * the current-texcoord constant.
 *
 * The verification is the same contract the affine extractor applies one
 * paragraph up: the recovered state must reproduce the interpreter, or the
 * draw stays interpreted.  The model is GL's own arithmetic (ffvertex's):
 *
 *   eye = MV * pos          u = eye.xyz / |eye.xyz|
 *   n'  = IT * n            (times the rescale factor when the shape has it)
 *   r   = u - 2 (n'.u) n'
 *   sphere.st = r.st / (2 |r + (0,0,1)|) + 1/2
 *
 * A check vertex whose |eye| or sphere denominator is degenerate is skipped
 * (the interpreter's own value would be garbage there too); at least two of
 * the three check vertices must survive and agree.
 */
static uint32_t
wc_hwtl_texgen_verify(struct wildcat_vbuf_render *wvr,
                      const struct wc_vs_semantics *sem,
                      const float *cbf, unsigned cbslots, unsigned nin,
                      int slot, float it_out[9], float mv_out[16],
                      float cur_out[4])
{
   uint32_t codes = sem->texgen_codes;
   bool need_eye = false;
   bool have_mv = sem->mv_t[0] >= 0 && sem->mv_t[1] >= 0 &&
                  sem->mv_t[2] >= 0 && sem->mv_t[3] >= 0;
   float it[9], cur[4];
   unsigned j, k, v, compared = 0;

   if (!codes || slot < 0 || (unsigned)slot >= WC_HWTL_MAX_OUT)
      return 0;
   if (sem->texgen_normalize)
      return 0;			/* GL_NORMALIZE: the CPU is exact, stay there */
   for (j = 0; j < 3; j++) {
      uint32_t c = (codes >> (8u * j)) & 0xffu;

      if (c == WC_TC_TEXGEN_SPHERE_MAP || c == WC_TC_TEXGEN_REFLECTION_MAP)
         need_eye = true;
   }
   /* Slots and bounds.  All three IT rows are declared whenever the normal
    * transform exists at all (load_state_mat4 registers rows 0..3). */
   for (j = 0; j < 3; j++)
      if (sem->mvinv[j] < 0 || (unsigned)sem->mvinv[j] >= cbslots)
         return 0;
   if (need_eye && !have_mv)
      return 0;
   if (have_mv)
      for (j = 0; j < 4; j++)
         if ((unsigned)sem->mv_t[j] >= cbslots)
            return 0;
   if (sem->in_pos < 0 || (unsigned)sem->in_pos >= nin)
      return 0;
   if (sem->in_normal >= 0) {
      if ((unsigned)sem->in_normal >= nin)
         return 0;
   } else if (sem->cur_normal < 0 ||
              (unsigned)sem->cur_normal >= cbslots) {
      return 0;
   }
   if (sem->texgen_out < 0 || sem->cur_tex[sem->texgen_out] < 0 ||
       (unsigned)sem->cur_tex[sem->texgen_out] >= cbslots)
      return 0;
   if (sem->texgen_rescale &&
       (sem->normal_scale < 0 || (unsigned)sem->normal_scale >= cbslots))
      return 0;

   for (j = 0; j < 3; j++)
      for (k = 0; k < 3; k++)
         it[3 * j + k] = cbf[sem->mvinv[j] * 4u + k];
   if (sem->texgen_rescale) {
      float s = cbf[sem->normal_scale * 4u];

      for (j = 0; j < 9; j++)
         it[j] *= s;
   }
   for (j = 0; j < 4; j++)
      cur[j] = cbf[sem->cur_tex[sem->texgen_out] * 4u + j];
   /* The packed layout carries no q: the engine samples at q = 1, so the
    * pass-through w must BE 1 (it is GL's current-texcoord default; an app
    * that set a projective current q stays on the CPU). */
   if (cur[3] != 1.0f)
      return 0;
   /* mv_out is stream order (row-major for a column vector); the CB rows are
    * the TRANSPOSE's rows, i.e. the columns. */
   for (j = 0; j < 4; j++)
      for (k = 0; k < 4; k++)
         mv_out[j * 4 + k] = have_mv ? cbf[sem->mv_t[k] * 4u + j] :
                             (j == k ? 1.0f : 0.0f);

   for (v = 0; v < WC_HWTL_CHECKS; v++) {
      const unsigned pv = 1u + 4u * nin + v;	/* check set 0 */
      const float *pos = wvr->hwtl_in[pv][sem->in_pos];
      const float *o = wvr->hwtl_out[pv][slot];
      const float *nsrc;
      float n[3], np[3], eye[3], u[3] = { 0, 0, 0 };
      float r[3] = { 0, 0, 0 }, sph[2] = { 0, 0 };
      float len2;
      bool ok = true;

      if (sem->in_normal >= 0) {
         nsrc = wvr->hwtl_in[pv][sem->in_normal];
      } else {
         nsrc = &cbf[sem->cur_normal * 4u];
      }
      n[0] = nsrc[0];
      n[1] = nsrc[1];
      n[2] = nsrc[2];
      for (j = 0; j < 3; j++)
         np[j] = it[3 * j] * n[0] + it[3 * j + 1] * n[1] +
                 it[3 * j + 2] * n[2];
      if (need_eye) {
         for (j = 0; j < 3; j++)
            eye[j] = 0.0f;
         for (k = 0; k < 4; k++)
            for (j = 0; j < 3; j++)
               eye[j] += pos[k] * cbf[sem->mv_t[k] * 4u + j];
         len2 = eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2];
         if (len2 < 1e-10f)
            continue;		/* degenerate for the interpreter too */
         len2 = 1.0f / sqrtf(len2);
         for (j = 0; j < 3; j++)
            u[j] = eye[j] * len2;
         {
            float d2 = 2.0f * (np[0] * u[0] + np[1] * u[1] + np[2] * u[2]);

            for (j = 0; j < 3; j++)
               r[j] = u[j] - d2 * np[j];
         }
         if (((codes >> 0) & 0xffu) == 0xab ||
             ((codes >> 8) & 0xffu) == 0xab) {
            float m2 = r[0] * r[0] + r[1] * r[1] +
                       (r[2] + 1.0f) * (r[2] + 1.0f);

            if (m2 < 1e-8f)
               continue;
            m2 = 0.5f / sqrtf(m2);
            sph[0] = r[0] * m2 + 0.5f;
            sph[1] = r[1] * m2 + 0.5f;
         }
      }
      for (j = 0; j < 4 && ok; j++) {
         uint32_t c = (codes >> (8u * j)) & 0xffu;
         float pred;

         if (c == 0xab)
            pred = sph[j];
         else if (c == WC_TC_TEXGEN_REFLECTION_MAP)
            pred = r[j];
         else if (c == WC_TC_TEXGEN_NORMAL_MAP)
            pred = np[j];
         else
            pred = cur[j];
         if (!(fabsf(pred - o[j]) <= 1e-3f * (fabsf(o[j]) + 1.0f)))
            ok = false;
      }
      if (!ok)
         return 0;
      compared++;
   }
   if (compared < 2)
      return 0;
   memcpy(it_out, it, sizeof(it));
   memcpy(cur_out, cur, sizeof(cur));
   return codes;
}

/*
 * READ the transform out of the tokens instead of interpreting the shader.
 *
 * The probe above is ~100 us and runs 34-38 times per ioquake3 frame; the
 * profile put the TGSI interpreter cluster at 10-11% of the frame in
 * both cvar settings, the largest driver cost after the pack loop
 * (docs/15-testing-and-instruments.md section 15.11).  A fixed-function GL 1.x
 * transform is not an opaque program: it is a MUL/MAD chain over four constant
 * columns plus a MOV per passthrough varying, and the matrix can simply be READ
 * out of the constant buffer.
 *
 * The precedent is wildcat_vbuf_two_unit_modulate_shader on the fragment side,
 * and so is the discipline: the tokens cannot be guessed, so they were captured
 * with WILDCAT_DUMP_VS=1 (below) from ioquake3.  Three distinct vertex programs
 * appear in `demo four`, recorded in
 * docs/13-linux-reference-drivers.md section 13.6:
 *
 *   #0  3 in, 3 out, 7 instructions -- position, colour, one texcoord
 *         0: MUL TEMP[0], CONST[0][0], IN[0].xxxx
 *         1: MAD TEMP[0], CONST[0][1], IN[0].yyyy, TEMP[0]
 *         2: MAD TEMP[0], CONST[0][2], IN[0].zzzz, TEMP[0]
 *         3: MAD OUT[0], CONST[0][3], IN[0].wwww, TEMP[0]
 *         4: MOV OUT[1], IN[1]
 *         5: MOV OUT[2], IN[2]
 *         6: END
 *   #1  2 in, 2 out, 6 instructions -- the same without the colour MOV
 *   #2  1 in, 1 out, 2 instructions -- MOV OUT[0], IN[0] then END, the
 *       already-transformed 2D path, which reads no constants at all
 *
 * So the shape recognised here is: an OPTIONAL four-instruction MVP chain,
 * then zero or more full-width passthrough MOVs from an input to an output,
 * then END.  That covers all three, and a two-texcoord program (which is what
 * multitexture emits) falls out as one more MOV without a new case.
 *
 * WHAT MAKES IT TRUSTWORTHY.  Two things, and the second is not optional:
 *
 *  - every register index, swizzle, write mask, modifier and opcode is checked,
 *    so an accepted program computes out = C[b]*x + C[b+1]*y + C[b+2]*z +
 *    C[b+3]*w by TGSI's own semantics, with no constant term.  Anything else
 *    fails and the interpreter runs, unchanged;
 *  - the check vertices in wc_hwtl_extract() are what turn "it looked like a
 *    transform" into "the matrix reproduces the shader", and the recogniser
 *    needs an equivalent.  It gets one: the FIRST time a program is recognised
 *    the interpreter still runs, both maps are computed, and they must agree
 *    (wc_hwtl_checked).  Only then is the interpreter skipped for it.
 *
 * WILDCAT_HWTL_READ=0 turns the recogniser off, which makes the A/B a single
 * build in the same way WILDCAT_HWTL=0 does for the whole path.
 */

/* A recognised vertex program, as a map from inputs to outputs. */
struct wc_hwtl_prog {
   unsigned nin;
   int mvp_out;			/* output the MAD chain writes, or -1 */
   unsigned mvp_in;		/* the input it transforms */
   const float *mvp;		/* CONST[base..base+3]: four columns */
   /*
    * Fixed-function fog.  The engine derives the fog coordinate in EYE space,
    * so it needs the modelview on its own rather than folded into the MVP
    * (proved from __TC3ValidateModelView@0013a628; see
    * docs/09-geometry-engine.md section 9.15).  st/mesa puts the
    * modelview in this same constant buffer and the fog chain names it, so it
    * is read here rather than probed.  Both are -1/NULL with no fog chain.
    */
   int fog_out;			/* output the fog chain writes, or -1 */
   const float *modelview;	/* CONST[mv_base..mv_base+3]: four columns */
   int copy_in[WC_HWTL_MAX_OUT];	/* output <- this input, or -1 */
   /* Read by wc_hwtl_recognise_lit: the colour output is the engine's
    * lighting and is neither read nor compared. */
   bool lit;
   /* For the skeleton (struct wc_hwtl_skel): the unlit chains' constant
    * bases, and the lit program's non-copy outputs. */
   unsigned mvp_base, mv_base;
   uint32_t computed;
};

static bool
wildcat_hwtl_read_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_HWTL_READ", true) ? 1 : 0;
   return cached != 0;
}

/* WILDCAT_HWTL_READ_LIT=0 interprets every lit program again. */
static bool
wildcat_hwtl_read_lit_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_HWTL_READ_LIT", true) ? 1 : 0;
   return cached != 0;
}

/* CONST[0][index], unswizzled and unmodified.  Constant buffer 0 only: a
 * second buffer would be a pointer this code does not hold. */
static bool
wc_hwtl_src_is_const(const struct tgsi_full_src_register *s, unsigned index)
{
   return s->Register.File == TGSI_FILE_CONSTANT &&
          !s->Register.Indirect && !s->Register.Absolute &&
          !s->Register.Negate && s->Register.Index == (int)index &&
          (!s->Register.Dimension ||
           (!s->Dimension.Indirect && s->Dimension.Index == 0)) &&
          s->Register.SwizzleX == TGSI_SWIZZLE_X &&
          s->Register.SwizzleY == TGSI_SWIZZLE_Y &&
          s->Register.SwizzleZ == TGSI_SWIZZLE_Z &&
          s->Register.SwizzleW == TGSI_SWIZZLE_W;
}

/* IN[input] broadcast from one component -- the .xxxx / .yyyy / .zzzz / .wwww
 * of the chain.  `component` is a TGSI_SWIZZLE_ value. */
static bool
wc_hwtl_src_is_input_splat(const struct tgsi_full_src_register *s,
                           unsigned input, unsigned component)
{
   return s->Register.File == TGSI_FILE_INPUT &&
          !s->Register.Indirect && !s->Register.Dimension &&
          !s->Register.Absolute && !s->Register.Negate &&
          s->Register.Index == (int)input &&
          s->Register.SwizzleX == component &&
          s->Register.SwizzleY == component &&
          s->Register.SwizzleZ == component &&
          s->Register.SwizzleW == component;
}

/* A source read straight through, from `file`, with no swizzle or modifier. */
static bool
wc_hwtl_src_is_plain(const struct tgsi_full_src_register *s, unsigned file)
{
   return s->Register.File == file &&
          !s->Register.Indirect && !s->Register.Dimension &&
          !s->Register.Absolute && !s->Register.Negate &&
          s->Register.Index >= 0 &&
          s->Register.SwizzleX == TGSI_SWIZZLE_X &&
          s->Register.SwizzleY == TGSI_SWIZZLE_Y &&
          s->Register.SwizzleZ == TGSI_SWIZZLE_Z &&
          s->Register.SwizzleW == TGSI_SWIZZLE_W;
}

/* A whole-register destination in `file`. */
static bool
wc_hwtl_dst_is_plain(const struct tgsi_full_dst_register *d, unsigned file)
{
   return d->Register.File == file && !d->Register.Indirect &&
          !d->Register.Dimension && d->Register.Index >= 0 &&
          d->Register.WriteMask == TGSI_WRITEMASK_XYZW;
}

/*
 * The fog chain writes and reads only .x, so its operands carry swizzles and
 * write masks the whole-register predicates above reject (`CONST[0][b].zyzz`,
 * `IN[0].yxxx`).  Only the x slot can affect a .x write, so these check that
 * slot and deliberately ignore the other three.
 */
static bool
wc_hwtl_dst_is_x(const struct tgsi_full_dst_register *d, unsigned file)
{
   return d->Register.File == file && !d->Register.Indirect &&
          !d->Register.Dimension && d->Register.Index >= 0 &&
          d->Register.WriteMask == TGSI_WRITEMASK_X;
}

/* `index` < 0 means "read it off here rather than check it". */
static bool
wc_hwtl_src_x_is(const struct tgsi_full_src_register *s, unsigned file,
                 int index, unsigned component)
{
   return s->Register.File == file &&
          !s->Register.Indirect && !s->Register.Absolute &&
          !s->Register.Negate && s->Register.Index >= 0 &&
          (index < 0 || s->Register.Index == index) &&
          (!s->Register.Dimension ||
           (!s->Dimension.Indirect && s->Dimension.Index == 0)) &&
          s->Register.SwizzleX == component;
}

/*
 * Four vec4s of host floats at CONST[base], from the very pointer the
 * interpreter would be handed.  The bound must be checked: a shader may name a
 * constant the application never uploaded, and reading past the buffer is not
 * something a wrong answer would make obvious.
 *
 * The alignment test is not decoration either -- sparc64 traps on an unaligned
 * float load.  Mesa's constant uploader gives far more than four bytes, so this
 * only ever costs the test.
 *
 * The interpreter path rejects a shader that produced a NaN or an infinity
 * (wc_hwtl_run_probe), and reading a matrix must not lose that: once a program
 * is trusted, a LATER draw could upload a degenerate matrix and nothing else
 * would look at it.  Sixteen tests on a cache miss; the probe they replace was
 * 100 us.
 */
static const float *
wc_hwtl_matrix_at(const struct draw_buffer_info *cb, unsigned base)
{
   const float *m;

   if (!cb->ptr || cb->size < (base + 4u) * 16u ||
       ((uintptr_t)cb->ptr & 3u) != 0)
      return NULL;
   m = (const float *)cb->ptr + base * 4u;
   for (unsigned i = 0; i < 16u; i++)
      if (!isfinite(m[i]))
         return NULL;
   return m;
}

/* Instructions in the fog chain, below. */
#define WC_HWTL_FOG_CHAIN 4u

/*
 * One instruction of the chain st/mesa emits for fixed-function fog:
 *
 *   MUL TEMP[t].x, IN[m].xxxx, CONST[0][b].z***
 *   MAD TEMP[t].x, IN[m].yxxx, CONST[0][b+1].z***, TEMP[t].x***
 *   MAD TEMP[t].x, IN[m].zxxx, CONST[0][b+2].z***, TEMP[t].x***
 *   MAD OUT[f].x,  IN[m].wxxx, CONST[0][b+3].z***, TEMP[t].x***
 *
 * i.e. `fog = row 2 of CONST[0][b..b+3] . vertex` = the SIGNED eye z.  Until
 * the mesa #15407 fix this chain was five instructions ending
 * `MOV OUT[f].x, |TEMP[t].xxxx|`: st/mesa took |eye z| per VERTEX, which
 * over-fogs a primitive that straddles the eye plane (|Ze| interpolated is
 * not |interpolated Ze|).  The absolute value now happens in the FRAGMENT
 * program -- the |fogc| the fog recognizer requires -- the vertex side hands
 * over the signed z, and with no modifier left on it the final MAD folds
 * straight into the output.  The abs'd five-instruction chain is no longer
 * emitted, and is deliberately no longer accepted.
 *
 * The dot product is what NAMES the modelview: the four columns at
 * CONST[0][b], of which the chain reads only the z component because only row 2
 * produces eye z.  The engine needs the whole matrix, and the whole matrix is
 * what sits in the buffer.
 *
 * Re-dumped (SOFTPIPE_DEBUG=vs on gl-1.0-fog-linear-floor) after
 * the #15407 fix; the transform chain in
 * the same program is at CONST[0][b+4..b+7] and is byte-identical to the MVP an
 * unfogged program carries at CONST[0][0..3], which is the cross-check that
 * b..b+3 is a second, different matrix rather than the same one re-read.
 *
 * Note the operand order is the mirror of the transform chain's -- input first,
 * constant second -- so this cannot be folded into that code.
 */
static bool
wc_hwtl_fog_step(const struct tgsi_full_instruction *inst, unsigned k,
                 unsigned mvp_in, unsigned num_outputs, int *temp,
                 unsigned *mv_base, int *fog_out)
{
   const struct tgsi_instruction *op = &inst->Instruction;
   const bool last = k == WC_HWTL_FOG_CHAIN - 1u;

   /* The first three instructions write the temporary; the last MAD writes
    * the fog output directly. */
   if (last) {
      if (!wc_hwtl_dst_is_x(&inst->Dst[0], TGSI_FILE_OUTPUT) ||
          inst->Dst[0].Register.Index >= (int)num_outputs)
         return false;
   } else if (!wc_hwtl_dst_is_x(&inst->Dst[0], TGSI_FILE_TEMPORARY)) {
      return false;
   }

   if (!wc_hwtl_src_x_is(&inst->Src[0], TGSI_FILE_INPUT, (int)mvp_in, k) ||
       !wc_hwtl_src_x_is(&inst->Src[1], TGSI_FILE_CONSTANT, -1,
                         TGSI_SWIZZLE_Z))
      return false;

   if (k == 0) {
      /* MUL: the temporary and the constant base are read off here, and every
       * later instruction is checked against them. */
      if (op->Opcode != TGSI_OPCODE_MUL || op->NumDstRegs != 1 ||
          op->NumSrcRegs != 2)
         return false;
      *temp = inst->Dst[0].Register.Index;
      *mv_base = (unsigned)inst->Src[1].Register.Index;
      return true;
   }

   if (op->Opcode != TGSI_OPCODE_MAD || op->NumDstRegs != 1 ||
       op->NumSrcRegs != 3 ||
       inst->Src[1].Register.Index != (int)(*mv_base + k) ||
       !wc_hwtl_src_x_is(&inst->Src[2], TGSI_FILE_TEMPORARY, *temp,
                         TGSI_SWIZZLE_X))
      return false;
   if (!last)
      return inst->Dst[0].Register.Index == *temp;
   *fog_out = inst->Dst[0].Register.Index;
   return true;
}

/*
 * An instruction whose every destination is a temporary or the point-size
 * output: the shape of ffvertex's build_pointsize (eye distance, attenuation,
 * clamp into OUT[PSIZE].x), which a program carries for EVERY draw once
 * GL_POINT_DISTANCE_ATTENUATION is set -- yquake2 sets it globally.
 */
static bool
wc_hwtl_writes_scratch(const struct tgsi_full_instruction *inst, int psize_out)
{
   unsigned j;

   if (!inst->Instruction.NumDstRegs)
      return false;
   for (j = 0; j < inst->Instruction.NumDstRegs; j++) {
      const struct tgsi_dst_register *d = &inst->Dst[j].Register;

      if (d->Indirect || d->Dimension)
         return false;
      if (d->File == TGSI_FILE_TEMPORARY)
         continue;
      if (d->File == TGSI_FILE_OUTPUT && psize_out >= 0 &&
          d->Index == psize_out)
         continue;
      return false;
   }
   return true;
}

static bool
wc_hwtl_recognise(const struct draw_context *draw, struct wc_hwtl_prog *prog)
{
   const struct draw_vertex_shader *dvs = draw->vs.vertex_shader;
   const struct draw_buffer_info *cb =
      &draw->pt.user.constants[MESA_SHADER_VERTEX][0];
   const struct tgsi_shader_info *info;
   struct tgsi_parse_context parse;
   unsigned instruction = 0, mvp_len = 0, mvp_base = 0;
   unsigned fog_start = 0, fog_len = 0, mv_base = 0;
   int temp = -1, fog_temp = -1, psize_out = -1;
   bool match = true, ended = false, fog_output = false, psize_tail;

   if (!dvs || !dvs->state.tokens)
      return false;
   info = &dvs->info;
   if (info->processor != MESA_SHADER_VERTEX)
      return false;
   if (!info->num_inputs || info->num_inputs > WC_HWTL_MAX_IN ||
       !info->num_outputs || info->num_outputs > WC_HWTL_MAX_OUT)
      return false;
   /*
    * Everything the straight-line reading below cannot account for.  The
    * per-instruction checks would reject most of these anyway (an immediate or
    * a system value is a source file this walk never accepts); stating them up
    * front is cheap and makes the behaviour explicit rather than implied.
    */
   if (info->immediate_count || info->num_system_values || info->uses_kill ||
       info->uses_instanceid || info->uses_vertexid ||
       info->uses_vertexid_nobase || info->uses_basevertex ||
       info->indirect_files || info->dim_indirect_files ||
       info->samplers_declared || info->images_declared ||
       info->shader_buffers_declared || (info->const_buffers_declared & ~1u))
      return false;

   prog->mvp_out = -1;
   prog->mvp_in = 0;
   prog->mvp = NULL;
   prog->fog_out = -1;
   prog->modelview = NULL;
   prog->lit = false;
   prog->nin = info->num_inputs;
   for (unsigned i = 0; i < WC_HWTL_MAX_OUT; i++)
      prog->copy_in[i] = -1;

   /*
    * A point-size output is never read by a triangle draw, the only kind
    * this path takes.  So with one present (and no fog output, whose chain
    * starts with the same MUL), every instruction after the transform chain
    * that writes nothing but temporaries or that output is skipped.  Nothing
    * accepted here reads a temporary the skipped ones wrote: a copy reads an
    * input, and the fog chain is not looked for.  The first sighting is
    * still checked against the interpreter like any other program
    * (docs/13-linux-reference-drivers.md section 13.6.4).
    */
   for (unsigned o = 0; o < info->num_outputs; o++) {
      if (info->output_semantic_name[o] == TGSI_SEMANTIC_PSIZE)
         psize_out = (int)o;
      else if (info->output_semantic_name[o] == TGSI_SEMANTIC_FOG)
         fog_output = true;
   }
   psize_tail = psize_out >= 0 && !fog_output;

   if (tgsi_parse_init(&parse, dvs->state.tokens) != TGSI_PARSE_OK)
      return false;
   while (match && !tgsi_parse_end_of_tokens(&parse)) {
      const struct tgsi_full_instruction *inst;
      const struct tgsi_instruction *op;

      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;
      inst = &parse.FullToken.FullInstruction;
      op = &inst->Instruction;
      if (ended || op->Saturate) {
         match = false;
         break;
      }
      /* The chain, if there is one, is the first thing in the program: it is
       * the only construct that writes the temporary. */
      if (instruction == 0)
         mvp_len = op->Opcode == TGSI_OPCODE_MUL ? 4u : 0u;
      if (psize_tail && mvp_len && instruction >= mvp_len &&
          wc_hwtl_writes_scratch(inst, psize_out)) {
         instruction++;
         continue;
      }
      /*
       * The fog chain starts at the first MUL after the transform chain: a MUL
       * out here can be nothing else, because the two chains are the only
       * constructs in an accepted program that write a temporary.  Claiming the
       * window is not the same as believing it -- if the chain's instructions
       * do not check out the whole program is refused, not partly trusted.
       */
      if (!fog_len && !psize_tail && mvp_len && instruction >= mvp_len &&
          op->Opcode == TGSI_OPCODE_MUL) {
         fog_start = instruction;
         fog_len = WC_HWTL_FOG_CHAIN;
      }

      if (instruction < mvp_len) {
         const unsigned k = instruction;	/* also the source component */
         const bool last = k == 3u;

         if (k == 0) {
            /* MUL TEMP[t], CONST[0][b], IN[m].xxxx -- t, b and m are read off
             * here and every later instruction is checked against them. */
            match = op->NumDstRegs == 1 && op->NumSrcRegs == 2 &&
                    wc_hwtl_dst_is_plain(&inst->Dst[0], TGSI_FILE_TEMPORARY) &&
                    inst->Src[0].Register.File == TGSI_FILE_CONSTANT &&
                    inst->Src[0].Register.Index >= 0 &&
                    inst->Src[1].Register.File == TGSI_FILE_INPUT &&
                    inst->Src[1].Register.Index >= 0 &&
                    inst->Src[1].Register.Index < (int)info->num_inputs;
            if (!match)
               break;
            temp = inst->Dst[0].Register.Index;
            mvp_base = (unsigned)inst->Src[0].Register.Index;
            prog->mvp_in = (unsigned)inst->Src[1].Register.Index;
            match = wc_hwtl_src_is_const(&inst->Src[0], mvp_base) &&
                    wc_hwtl_src_is_input_splat(&inst->Src[1], prog->mvp_in,
                                               TGSI_SWIZZLE_X);
         } else {
            /* MAD <dst>, CONST[0][b+k], IN[m].<k><k><k><k>, TEMP[t] */
            match = op->Opcode == TGSI_OPCODE_MAD &&
                    op->NumDstRegs == 1 && op->NumSrcRegs == 3 &&
                    wc_hwtl_src_is_const(&inst->Src[0], mvp_base + k) &&
                    wc_hwtl_src_is_input_splat(&inst->Src[1], prog->mvp_in, k) &&
                    wc_hwtl_src_is_plain(&inst->Src[2], TGSI_FILE_TEMPORARY) &&
                    inst->Src[2].Register.Index == temp;
            if (!match)
               break;
            if (!last) {
               match = wc_hwtl_dst_is_plain(&inst->Dst[0],
                                            TGSI_FILE_TEMPORARY) &&
                       inst->Dst[0].Register.Index == temp;
            } else {
               match = wc_hwtl_dst_is_plain(&inst->Dst[0], TGSI_FILE_OUTPUT) &&
                       inst->Dst[0].Register.Index < (int)info->num_outputs;
               if (match)
                  prog->mvp_out = inst->Dst[0].Register.Index;
            }
         }
      } else if (fog_len && instruction - fog_start < fog_len) {
         match = wc_hwtl_fog_step(inst, instruction - fog_start, prog->mvp_in,
                                  info->num_outputs, &fog_temp, &mv_base,
                                  &prog->fog_out);
         if (!match)
            break;
      } else if (op->Opcode == TGSI_OPCODE_MOV) {
         /* MOV OUT[o], IN[m] -- a varying passed straight through. */
         match = op->NumDstRegs == 1 && op->NumSrcRegs == 1 &&
                 wc_hwtl_dst_is_plain(&inst->Dst[0], TGSI_FILE_OUTPUT) &&
                 inst->Dst[0].Register.Index < (int)info->num_outputs &&
                 wc_hwtl_src_is_plain(&inst->Src[0], TGSI_FILE_INPUT) &&
                 inst->Src[0].Register.Index < (int)info->num_inputs;
         if (!match)
            break;
         /* An output written twice would make the LAST write the answer.
          * Refuse rather than reason about the order. */
         match = prog->copy_in[inst->Dst[0].Register.Index] < 0 &&
                 inst->Dst[0].Register.Index != prog->mvp_out &&
                 inst->Dst[0].Register.Index != prog->fog_out;
         prog->copy_in[inst->Dst[0].Register.Index] =
            inst->Src[0].Register.Index;
      } else if (op->Opcode == TGSI_OPCODE_END) {
         match = op->NumDstRegs == 0 && op->NumSrcRegs == 0;
         ended = true;
      } else {
         match = false;
      }
      instruction++;
   }
   tgsi_parse_free(&parse);
   if (!match || !ended || instruction != info->num_instructions)
      return false;
   /* A truncated chain would leave the temporary half-written and the output
    * unwritten; nothing above can reach END mid-chain, but say so. */
   if (mvp_len && prog->mvp_out < 0)
      return false;
   /* A chain that started and did not reach its MOV leaves no output. */
   if (fog_len && prog->fog_out < 0)
      return false;

   if (mvp_len) {
      prog->mvp = wc_hwtl_matrix_at(cb, mvp_base);
      if (!prog->mvp)
         return false;
   }
   if (fog_len) {
      prog->modelview = wc_hwtl_matrix_at(cb, mv_base);
      if (!prog->modelview)
         return false;
   }
   prog->mvp_base = mvp_base;
   prog->mv_base = mv_base;
   prog->computed = 0;
   return true;
}

/*
 * The LIT fixed-function program, read rather than interpreted.
 *
 * wc_hwtl_recognise() reads the unlit shapes token by token; a lit program
 * carries the lighting code and is refused there, so every new constant
 * buffer -- each object's own modelview -- went to the interpreter.  planet
 * ran 27k probes a run that way, ~45% of its cycles in tgsi_exec.
 *
 * A lit draw takes three things from the maps: the input count, the
 * position, and the texture coordinates.  The colour output is the engine's
 * own lighting; the lit path never reads its map.  So:
 *
 *  - the position is ffvertex's build_hpos, the MVP applied to the position
 *    input.  The semantics table recorded the four MVP rows'
 *    constant slots (STATE_MVP_MATRIX_TRANSPOSE, one uniform per row) and
 *    the position input, which is all that needs;
 *  - a texture coordinate is taken only as a plain `MOV OUT[o], IN[m]`.
 *    One written by anything else (the texture matrix, texgen) makes this
 *    refuse, and the interpreter keeps serving the program, as before.
 *
 * Like the unlit reader, the first sighting of a program runs both and the
 * read is believed only if it reproduced the interpreter (the checked-
 * programs table); the position map being a function of those four rows
 * and nothing else is what that check confirms for the program.
 * docs/13-linux-reference-drivers.md section 13.6.4.
 */
/*
 * The lit position map's matrix, gathered from the MVP row slots into
 * `mvp_store`: out[i] = sum_j C[mvp_t[j]][i] * in[j], which
 * wc_hwtl_prog_slot reads as a[i][j] = mvp[j * 4 + i].  A non-finite entry
 * refuses the read, as wc_hwtl_matrix_at does for the unlit chain: the probe
 * that would have caught it is not run once the program is trusted.
 */
static bool
wc_hwtl_lit_mvp(const struct wc_vs_semantics *sem, const float (*c)[4],
                float mvp_store[16], struct wc_hwtl_prog *prog)
{
   unsigned i, j;

   for (j = 0; j < 4; j++)
      for (i = 0; i < 4; i++) {
         const float v = c[sem->mvp_t[j]][i];

         if (!isfinite(v))
            return false;
         mvp_store[j * 4u + i] = v;
      }
   prog->mvp = mvp_store;
   return true;
}

static bool
wc_hwtl_recognise_lit(const struct draw_context *draw,
                      const struct wc_vs_semantics *sem,
                      const unsigned coord_index[2], float mvp_store[16],
                      struct wc_hwtl_prog *prog)
{
   const struct draw_vertex_shader *dvs = draw->vs.vertex_shader;
   const struct draw_buffer_info *cb =
      &draw->pt.user.constants[MESA_SHADER_VERTEX][0];
   const struct tgsi_shader_info *info;
   const float (*c)[4];
   struct tgsi_parse_context parse;
   bool computed[WC_HWTL_MAX_OUT] = { false };
   bool written[WC_HWTL_MAX_OUT] = { false };
   unsigned cslots, i, j;
   int pos_out;

   if (!sem || !sem->lit || sem->in_pos < 0 || !dvs || !dvs->state.tokens)
      return false;
   info = &dvs->info;
   if (info->processor != MESA_SHADER_VERTEX || !info->num_inputs ||
       info->num_inputs > WC_HWTL_MAX_IN || !info->num_outputs ||
       info->num_outputs > WC_HWTL_MAX_OUT ||
       (unsigned)sem->in_pos >= info->num_inputs)
      return false;
   if (info->num_system_values || info->uses_kill ||
       info->uses_instanceid || info->uses_vertexid ||
       info->uses_vertexid_nobase || info->uses_basevertex ||
       (info->indirect_files & (1u << TGSI_FILE_OUTPUT)) ||
       info->samplers_declared || info->images_declared ||
       info->shader_buffers_declared || (info->const_buffers_declared & ~1u))
      return false;
   if (!cb->ptr || cb->size < 16u)
      return false;
   c = (const float (*)[4])cb->ptr;
   cslots = cb->size / 16u;
   for (j = 0; j < 4; j++)
      if (sem->mvp_t[j] < 0 || (unsigned)sem->mvp_t[j] >= cslots)
         return false;
   pos_out = draw_find_shader_output(draw, TGSI_SEMANTIC_POSITION, 0);
   if (pos_out < 0 || (unsigned)pos_out >= info->num_outputs)
      return false;

   prog->nin = info->num_inputs;
   prog->mvp_out = pos_out;
   prog->mvp_in = (unsigned)sem->in_pos;
   prog->fog_out = -1;
   prog->modelview = NULL;
   prog->lit = true;
   for (i = 0; i < WC_HWTL_MAX_OUT; i++)
      prog->copy_in[i] = -1;

   /* Which outputs are plain input copies, and which anything else writes. */
   if (tgsi_parse_init(&parse, dvs->state.tokens) != TGSI_PARSE_OK)
      return false;
   while (!tgsi_parse_end_of_tokens(&parse)) {
      const struct tgsi_full_instruction *inst;

      tgsi_parse_token(&parse);
      if (parse.FullToken.Token.Type != TGSI_TOKEN_TYPE_INSTRUCTION)
         continue;
      inst = &parse.FullToken.FullInstruction;
      for (j = 0; j < inst->Instruction.NumDstRegs; j++) {
         const struct tgsi_full_dst_register *d = &inst->Dst[j];
         int o = d->Register.Index;

         if (d->Register.File != TGSI_FILE_OUTPUT)
            continue;
         if (o < 0 || o >= (int)info->num_outputs) {
            tgsi_parse_free(&parse);
            return false;
         }
         if (inst->Instruction.Opcode == TGSI_OPCODE_MOV &&
             !inst->Instruction.Saturate &&
             inst->Instruction.NumSrcRegs == 1 &&
             wc_hwtl_dst_is_plain(d, TGSI_FILE_OUTPUT) &&
             wc_hwtl_src_is_plain(&inst->Src[0], TGSI_FILE_INPUT) &&
             inst->Src[0].Register.Index < (int)info->num_inputs &&
             !written[o])
            prog->copy_in[o] = inst->Src[0].Register.Index;
         else
            computed[o] = true;
         written[o] = true;
      }
   }
   tgsi_parse_free(&parse);
   for (i = 0; i < WC_HWTL_MAX_OUT; i++)
      if (computed[i])
         prog->copy_in[i] = -1;
   /* The position is the MVP chain's, never a copy. */
   if (!computed[pos_out])
      return false;
   /* A texcoord the draw would use must be a copy or not written at all. */
   for (i = 0; i < 2; i++) {
      int t = draw_find_shader_output(draw, TGSI_SEMANTIC_TEXCOORD,
                                      coord_index[i]);

      if (t < 0)
         t = draw_find_shader_output(draw, TGSI_SEMANTIC_GENERIC,
                                     coord_index[i]);
      if (t >= 0 && (unsigned)t < WC_HWTL_MAX_OUT && computed[t])
         return false;
   }

   prog->computed = 0;
   for (i = 0; i < WC_HWTL_MAX_OUT; i++)
      if (computed[i])
         prog->computed |= 1u << i;
   return wc_hwtl_lit_mvp(sem, c, mvp_store, prog);
}

/*
 * A trusted program's maps from its skeleton and the CURRENT constants: the
 * recognisers' own result for this draw, without parsing the tokens again
 * (the parse was ~1% of a Quake II frame, run on every cache miss).  Every
 * check that depends on the draw rather than on the tokens runs here too:
 * the matrices' bounds and finiteness, and -- lit -- that no texcoord output
 * this draw uses is a computed one.
 */
static bool
wc_hwtl_prog_rebuild(const struct draw_context *draw,
                     const struct wc_vs_semantics *sem,
                     const unsigned coord_index[2], float mvp_store[16],
                     const struct wc_hwtl_skel *k, struct wc_hwtl_prog *prog)
{
   const struct draw_buffer_info *cb =
      &draw->pt.user.constants[MESA_SHADER_VERTEX][0];
   unsigned i;

   prog->nin = draw->vs.vertex_shader->info.num_inputs;
   prog->mvp_out = k->mvp_out;
   prog->mvp_in = k->mvp_in;
   prog->mvp = NULL;
   prog->fog_out = k->fog_out;
   prog->modelview = NULL;
   prog->lit = k->lit;
   prog->mvp_base = k->mvp_base;
   prog->mv_base = k->mv_base;
   prog->computed = k->computed;
   for (i = 0; i < WC_HWTL_MAX_OUT; i++)
      prog->copy_in[i] = k->copy_in[i];

   if (k->lit) {
      unsigned cslots;

      if (!sem || !sem->lit || !cb->ptr || cb->size < 16u)
         return false;
      cslots = cb->size / 16u;
      for (i = 0; i < 4; i++)
         if (sem->mvp_t[i] < 0 || (unsigned)sem->mvp_t[i] >= cslots)
            return false;
      for (i = 0; i < 2; i++) {
         int t = draw_find_shader_output(draw, TGSI_SEMANTIC_TEXCOORD,
                                         coord_index[i]);

         if (t < 0)
            t = draw_find_shader_output(draw, TGSI_SEMANTIC_GENERIC,
                                        coord_index[i]);
         if (t >= 0 && (unsigned)t < WC_HWTL_MAX_OUT &&
             (k->computed & (1u << t)))
            return false;
      }
      return wc_hwtl_lit_mvp(sem, (const float (*)[4])cb->ptr, mvp_store,
                             prog);
   }
   if (k->mvp_out >= 0) {
      prog->mvp = wc_hwtl_matrix_at(cb, k->mvp_base);
      if (!prog->mvp)
         return false;
   }
   if (k->fog_out >= 0) {
      prog->modelview = wc_hwtl_matrix_at(cb, k->mv_base);
      if (!prog->modelview)
         return false;
   }
   return true;
}

/*
 * One output's affine map, read out of the recognised program.
 *
 * The form is wc_hwtl_extract()'s exactly:
 *     out[i] = sum_j a[i][j] * in[src][j] + bias[i]
 *
 * The chain computes out = C[b]*x + C[b+1]*y + C[b+2]*z + C[b+3]*w, so
 * C[b+j] is the column scaled by input component j and a[i][j] = mvp[j*4 + i].
 * A passthrough MOV is the identity.  bias is zero in both cases: neither form
 * has a constant term, which is also why the all-zero probe vertex returns zero
 * and the interpreter agrees.
 *
 * Returns false for an output the program does not write, leaving `out` zeroed
 * -- i.e. `present` false, which is what wc_hwtl_extract() leaves on failure.
 */
static bool
wc_hwtl_prog_slot(const struct wc_hwtl_prog *prog, int slot,
                  struct wc_hwtl_slot *out)
{
   bool any = false;
   unsigned i, j;

   memset(out, 0, sizeof(*out));
   if (slot < 0 || (unsigned)slot >= WC_HWTL_MAX_OUT)
      return false;
   if (slot == prog->mvp_out) {
      for (i = 0; i < 4; i++)
         for (j = 0; j < 4; j++) {
            out->a[i][j] = prog->mvp[j * 4u + i];
            if (out->a[i][j] != 0.0f)
               any = true;
         }
      out->src = prog->mvp_in;
   } else if (prog->copy_in[slot] >= 0) {
      for (i = 0; i < 4; i++)
         out->a[i][i] = 1.0f;
      out->src = (unsigned)prog->copy_in[slot];
      any = true;
   } else {
      return false;
   }
   out->present = true;
   /* wc_hwtl_extract() reports an output that depends on no input as constant
    * with src 0.  A zero matrix is the one way this form can do that; matching
    * it keeps the two answers comparable field for field. */
   if (!any) {
      out->linear = false;
      out->src = 0;
   } else {
      out->linear = true;
   }
   return true;
}

/*
 * Do the read and the interpretation agree?
 *
 * A tolerance rather than bit equality.  The two are expected to agree
 * exactly -- the interpreter's basis vertex multiplies one column by 1.0f and
 * adds three products with 0.0f, which is exact -- but pinning the check to the
 * last bit would make a compiler's contraction choice, not a wrong matrix, the
 * thing that poisons a program.
 */
static bool
wc_hwtl_slot_same(const struct wc_hwtl_slot *a, const struct wc_hwtl_slot *b)
{
   unsigned i, j;

   if (a->present != b->present)
      return false;
   if (!a->present)
      return true;
   if (a->linear != b->linear)
      return false;
   if (a->linear && (a->src != b->src || a->two != b->two ||
                     (a->two && a->src2 != b->src2)))
      return false;
   for (i = 0; i < 4; i++) {
      if (fabsf(a->bias[i] - b->bias[i]) >
          1e-6f * (fabsf(a->bias[i]) + 1.0f))
         return false;
      if (!a->linear)
         continue;
      for (j = 0; j < 4; j++)
         if (fabsf(a->a[i][j] - b->a[i][j]) >
             1e-6f * (fabsf(a->a[i][j]) + 1.0f))
            return false;
   }
   return true;
}

static bool
wc_hwtl_agrees(const struct wc_hwtl_prog *prog, int slot,
               const struct wc_hwtl_slot *probed)
{
   struct wc_hwtl_slot read;

   wc_hwtl_prog_slot(prog, slot, &read);
   return wc_hwtl_slot_same(&read, probed);
}

/* The checked-programs table.  NULL when this program has not been checked. */
static struct wc_hwtl_checked *
wc_hwtl_checked_find(struct wildcat_vbuf_render *wvr, const void *tokens,
                     unsigned shape)
{
   for (unsigned i = 0; i < wvr->hwtl_nchecked; i++)
      if (wvr->hwtl_checked[i].tokens == tokens &&
          wvr->hwtl_checked[i].shape == shape)
         return &wvr->hwtl_checked[i];
   return NULL;
}

static void
wc_hwtl_checked_add(struct wildcat_vbuf_render *wvr, const void *tokens,
                    unsigned shape, bool trusted,
                    const struct wc_hwtl_prog *prog)
{
   struct wc_hwtl_checked *e;

   if (wvr->hwtl_nchecked >= WC_HWTL_CHECKED_MAX)
      return;
   e = &wvr->hwtl_checked[wvr->hwtl_nchecked++];
   e->tokens = tokens;
   e->shape = shape;
   e->trusted = trusted;
   memset(&e->skel, 0, sizeof(e->skel));
   if (!trusted)
      return;
   e->skel.lit = prog->lit;
   e->skel.mvp_out = (int8_t)prog->mvp_out;
   e->skel.fog_out = (int8_t)prog->fog_out;
   e->skel.mvp_in = (uint8_t)prog->mvp_in;
   e->skel.mvp_base = (uint16_t)prog->mvp_base;
   e->skel.mv_base = (uint16_t)prog->mv_base;
   e->skel.computed = prog->computed;
   for (unsigned i = 0; i < WC_HWTL_MAX_OUT; i++)
      e->skel.copy_in[i] = (int8_t)prog->copy_in[i];
   e->skel.valid = true;
}

/*
 * WILDCAT_DUMP_VS -- the vertex-side counterpart of WILDCAT_DUMP_FS.
 *
 * The probe above costs ~100 us and runs 34-38 times per ioquake3 frame, which
 * a profile measured at 10-11% of the frame.  A fixed-function GL
 * 1.x transform is a handful of DP4/MUL/MAD instructions over a constant
 * matrix, so it can be READ instead of interpreted -- but only against the
 * tokens the Mesa state tracker really emits, and exactly as with the fragment
 * environment those cannot be guessed.  This is how they are obtained: run the
 * app with WILDCAT_DUMP_VS=1 and read back, for each distinct vertex program,
 *
 *   - the TGSI,
 *   - the constant buffer as vec4s, and
 *   - the affine maps the probe recovered from it,
 *
 * so a constant index can be matched to a matrix row by inspection rather than
 * by assumption.  Dumped once per distinct token allocation.
 */
#define WC_HWTL_DUMP_MAX	8u
#define WC_HWTL_DUMP_CONSTS	16u

static void
wc_hwtl_dump_slot(const char *what, int slot, const struct wc_hwtl_slot *s,
                  const float a2[4][4])
{
   if (slot < 0) {
      mesa_logw("wildcat:   %s: absent", what);
      return;
   }
   if (!s->present) {
      mesa_logw("wildcat:   %s: output %d, NOT affine", what, slot);
      return;
   }
   if (!s->linear) {
      mesa_logw("wildcat:   %s: output %d, constant "
                "[%.6f %.6f %.6f %.6f]", what, slot,
                s->bias[0], s->bias[1], s->bias[2], s->bias[3]);
      return;
   }
   mesa_logw("wildcat:   %s: output %d = M * in[%u] + b%s", what, slot, s->src,
             s->two ? " + M2 * in[src2]" : "");
   for (unsigned i = 0; i < 4; i++)
      mesa_logw("wildcat:     M[%u] = [%.6f %.6f %.6f %.6f]  b[%u] = %.6f",
                i, s->a[i][0], s->a[i][1], s->a[i][2], s->a[i][3],
                i, s->bias[i]);
   if (s->two && a2) {
      mesa_logw("wildcat:     src2 = in[%u]", s->src2);
      for (unsigned i = 0; i < 4; i++)
         mesa_logw("wildcat:     M2[%u] = [%.6f %.6f %.6f %.6f]", i,
                   a2[i][0], a2[i][1], a2[i][2], a2[i][3]);
   }
}

static void
wc_hwtl_dump_vs(const struct draw_context *draw,
                const struct wc_hwtl_cache *e)
{
   static const void *dumped[WC_HWTL_DUMP_MAX];
   static unsigned ndumped;
   static int enabled = -1;
   const struct draw_vertex_shader *dvs = draw->vs.vertex_shader;
   const struct draw_buffer_info *cb =
      &draw->pt.user.constants[MESA_SHADER_VERTEX][0];
   const float *c = cb->ptr;
   unsigned nvec4;

   if (enabled < 0)
      enabled = debug_get_bool_option("WILDCAT_DUMP_VS", false) ? 1 : 0;
   if (!enabled)
      return;
   if (!dvs || !dvs->state.tokens)
      return;
   for (unsigned i = 0; i < ndumped; i++)
      if (dumped[i] == dvs->state.tokens)
         return;
   if (ndumped >= WC_HWTL_DUMP_MAX)
      return;
   dumped[ndumped++] = dvs->state.tokens;

   mesa_logw("wildcat: VERTEX program #%u, %u inputs, %u outputs, "
             "%u instructions, const buffer %u bytes:", ndumped - 1u,
             dvs->info.num_inputs, dvs->info.num_outputs,
             dvs->info.num_instructions, cb->size);
   tgsi_dump(dvs->state.tokens, 0);

   for (unsigned i = 0; i < dvs->info.num_inputs; i++)
      mesa_logw("wildcat:   IN[%u] semantic %u index %u", i,
                dvs->info.input_semantic_name[i],
                dvs->info.input_semantic_index[i]);
   for (unsigned i = 0; i < dvs->info.num_outputs; i++)
      mesa_logw("wildcat:   OUT[%u] semantic %u index %u", i,
                dvs->info.output_semantic_name[i],
                dvs->info.output_semantic_index[i]);

   nvec4 = c ? MIN2(cb->size / 16u, WC_HWTL_DUMP_CONSTS) : 0u;
   for (unsigned i = 0; i < nvec4; i++)
      mesa_logw("wildcat:   CONST[%u] = [%.6f %.6f %.6f %.6f]", i,
                c[i * 4 + 0], c[i * 4 + 1], c[i * 4 + 2], c[i * 4 + 3]);

   mesa_logw("wildcat:   recovered maps (nin %u):", e->nin);
   wc_hwtl_dump_slot("pos", e->pos_slot, &e->pos, NULL);
   wc_hwtl_dump_slot("col", e->col_slot, &e->col, NULL);
   wc_hwtl_dump_slot("tex0", e->tex_slot[0], &e->tex[0], e->tex_a2[0]);
   wc_hwtl_dump_slot("tex1", e->tex_slot[1], &e->tex[1], e->tex_a2[1]);
}

/*
 * Read one attribute of one vertex as four floats.  Returns false for a format
 * this path does not decode; the caller then falls back rather than guess.
 *
 * `always_inline` is not decoration.  This is called three times per vertex --
 * about 63000 times per ioquake3 frame -- and left out of line it showed up in
 * a profile as 7.52% of the frame in `wc_hwtl_fetch.isra.0`,
 * on top of 10.15% in the caller.  Inlined, the format switch and the
 * alignment test below are loop-invariant and GCC hoists them out of the
 * per-vertex loop entirely.
 *
 * The float cases used to be `memcpy`, because sparc64 traps on an unaligned
 * load and a GL vertex array may be packed to any offset.  But SPARC GCC emits
 * those small copies OUT OF LINE (the same trap the direct-pack work hit in
 * profiled), so every vertex paid three calls into libc.  `a->aligned` is
 * computed once per draw, so the common aligned array now takes plain loads
 * and only a genuinely misaligned one pays memcpy.
 */
/*
 * UNORM8 decode, without the integer-to-float conversion.
 *
 * sparc64 has no register path from an integer register to a float register, so
 * `p[0] * (1.0f / 255.0f)` compiles to a store to the stack, a load into an FP
 * register, fitos, fmuls and a store of the result -- five operations with two
 * dependent L1 accesses, per channel, per vertex.  Profiling
 * `glnativemultitex bench -c 0` found those arms at ~16% of wildcat_hwtl_draw,
 * with the store/load pair visible in the annotation
 * (`st %g1,[%fp+0x4f7]` / `ld [%fp+0x4f7],%f8`).
 *
 * The table holds all 256 results, so the decode becomes one load.  It is filled
 * at run time with the SAME expression it replaces, on the same FPU: the values
 * are therefore bit-identical by construction rather than by an argument about
 * how the compiler folds a constant.  util_call_once makes that safe for
 * concurrent contexts and costs one relaxed load per install.
 */
static float wc_hwtl_unorm8[256];
static util_once_flag wc_hwtl_unorm8_once = UTIL_ONCE_FLAG_INIT;

static void
wc_hwtl_unorm8_init(void)
{
   unsigned i;

   for (i = 0; i < 256; i++)
      wc_hwtl_unorm8[i] = i * (1.0f / 255.0f);
}

static ALWAYS_INLINE bool
wc_hwtl_fetch(const struct wc_hwtl_attr *a, unsigned index, float out[4])
{
   const uint8_t *p = a->base + (size_t)index * a->stride;

   switch (a->format) {
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
      if (a->aligned) {
         const float *f = (const float *)p;

         out[0] = f[0]; out[1] = f[1]; out[2] = f[2]; out[3] = f[3];
      } else {
         memcpy(out, p, 4 * sizeof(float));
      }
      return true;
   case PIPE_FORMAT_R32G32B32_FLOAT:
      out[3] = 1.0f;
      if (a->aligned) {
         const float *f = (const float *)p;

         out[0] = f[0]; out[1] = f[1]; out[2] = f[2];
      } else {
         memcpy(out, p, 3 * sizeof(float));
      }
      return true;
   case PIPE_FORMAT_R32G32_FLOAT:
      out[2] = 0.0f;
      out[3] = 1.0f;
      if (a->aligned) {
         const float *f = (const float *)p;

         out[0] = f[0]; out[1] = f[1];
      } else {
         memcpy(out, p, 2 * sizeof(float));
      }
      return true;
   case PIPE_FORMAT_R32_FLOAT:
      out[1] = out[2] = 0.0f;
      out[3] = 1.0f;
      if (a->aligned)
         out[0] = *(const float *)p;
      else
         memcpy(out, p, sizeof(float));
      return true;
   case PIPE_FORMAT_R8G8B8A8_UNORM:
      out[0] = wc_hwtl_unorm8[p[0]];
      out[1] = wc_hwtl_unorm8[p[1]];
      out[2] = wc_hwtl_unorm8[p[2]];
      out[3] = wc_hwtl_unorm8[p[3]];
      return true;
   case PIPE_FORMAT_B8G8R8A8_UNORM:
      out[0] = wc_hwtl_unorm8[p[2]];
      out[1] = wc_hwtl_unorm8[p[1]];
      out[2] = wc_hwtl_unorm8[p[0]];
      out[3] = wc_hwtl_unorm8[p[3]];
      return true;
   case PIPE_FORMAT_R8G8B8_UNORM:
      out[0] = wc_hwtl_unorm8[p[0]];
      out[1] = wc_hwtl_unorm8[p[1]];
      out[2] = wc_hwtl_unorm8[p[2]];
      out[3] = 1.0f;
      return true;
   default:
      /* Every other format the attribute resolution let through: GL's byte,
       * short, int and double arrays (the vendor converts the same sources
       * in __TCConvert*).  Missing components come back as (0, 0, 0, 1), GL's
       * attribute default. */
      if (a->fetch) {
         a->fetch(out, p, 0, 0);
         return true;
      }
      out[0] = out[1] = out[2] = 0.0f;
      out[3] = 1.0f;
      return false;
   }
}

/*
 * Mesa's decoder for a vertex format the switch above does not list -- the
 * same per-format fetch the draw module's translate stage runs, so a draw
 * decodes identically on either path.  It reads through memcpy, so an
 * unaligned element is safe on sparc64.  NULL for a pure integer format,
 * which no fixed-function attribute sources and which has no float fetch.
 */
static util_format_fetch_rgba_func_ptr
wc_hwtl_generic_fetch(enum pipe_format f)
{
   const struct util_format_description *d = util_format_description(f);

   if (!d || d->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       util_format_is_pure_integer(f))
      return NULL;
   return util_format_fetch_rgba_func(f);
}

/* Bytes wc_hwtl_fetch() reads; 0 for a format it does not decode. */
static unsigned
wc_hwtl_format_size(enum pipe_format f)
{
   switch (f) {
   case PIPE_FORMAT_R32G32B32A32_FLOAT:	return 16;
   case PIPE_FORMAT_R32G32B32_FLOAT:	return 12;
   case PIPE_FORMAT_R32G32_FLOAT:	return 8;
   case PIPE_FORMAT_R32_FLOAT:		return 4;
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:	return 4;
   case PIPE_FORMAT_R8G8B8_UNORM:	return 3;
   default:
      return wc_hwtl_generic_fetch(f) ? util_format_get_blocksize(f) : 0;
   }
}

/* Whether the switch in wc_hwtl_fetch lists the format itself. */
static bool
wc_hwtl_format_listed(enum pipe_format f)
{
   switch (f) {
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R32G32B32_FLOAT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_R8G8B8_UNORM:
      return true;
   default:
      return false;
   }
}

/*
 * The formats wc_hwtl_fetch decodes into [0,1] by construction: an 8-bit
 * unsigned channel over 255, plus R8G8B8's literal 1.0f alpha.  Everything else
 * it accepts is float and carries whatever the application wrote.
 */
static bool
wc_hwtl_format_is_unorm8(enum pipe_format f)
{
   return f == PIPE_FORMAT_R8G8B8A8_UNORM || f == PIPE_FORMAT_B8G8R8A8_UNORM ||
          f == PIPE_FORMAT_R8G8B8_UNORM;
}

/*
 * The position components a format carries, or 0 when the packer cannot
 * decode it.  The packed vertex carries (x, y, z) and the engine supplies
 * w = 1, so up to three components of any decodable type go out as they are
 * (a missing z is 0, GL's default); a fourth is only right when every w is 1,
 * which wildcat_hwtl_draw checks before taking the draw.
 */
static unsigned
wc_hwtl_position_components(enum pipe_format f)
{
   const struct util_format_description *d = util_format_description(f);

   if (!d || !wc_hwtl_format_size(f))
      return 0;
   return d->nr_channels;
}

static void
wc_hwtl_apply(const struct wc_hwtl_slot *s, const float in[4], float out[4])
{
   unsigned i;

   for (i = 0; i < 4; i++)
      out[i] = s->bias[i] + s->a[i][0] * in[0] + s->a[i][1] * in[1] +
               s->a[i][2] * in[2] + s->a[i][3] * in[3];
}

/* The second input's term of a two-input map, added to `out`. */
static inline void
wc_hwtl_apply_add2(const float a2[4][4], const float in2[4], float out[4])
{
   unsigned i;

   for (i = 0; i < 4; i++)
      out[i] += a2[i][0] * in2[0] + a2[i][1] * in2[1] +
                a2[i][2] * in2[2] + a2[i][3] * in2[3];
}

static bool
wc_hwtl_is_identity(const struct wc_hwtl_slot *s)
{
   unsigned i, j;

   for (i = 0; i < 4; i++) {
      if (s->bias[i] != 0.0f)
         return false;
      for (j = 0; j < 4; j++)
         if (s->a[i][j] != (i == j ? 1.0f : 0.0f))
            return false;
   }
   return true;
}

/* Sequence positions of the three corners of triangle `tri` of `mode`. */
static void
wc_hwtl_triangle(enum mesa_prim mode, unsigned tri, unsigned v[3])
{
   switch (mode) {
   case MESA_PRIM_TRIANGLE_STRIP:
      /* Odd triangles swap two corners so the winding does not alternate. */
      if (tri & 1u) {
         v[0] = tri + 1; v[1] = tri; v[2] = tri + 2;
      } else {
         v[0] = tri; v[1] = tri + 1; v[2] = tri + 2;
      }
      return;
   case MESA_PRIM_TRIANGLE_FAN:
   case MESA_PRIM_POLYGON:
      v[0] = 0; v[1] = tri + 1; v[2] = tri + 2;
      return;
   case MESA_PRIM_QUADS:
      v[0] = (tri >> 1) * 4u;
      v[1] = v[0] + ((tri & 1u) ? 2u : 1u);
      v[2] = v[0] + ((tri & 1u) ? 3u : 2u);
      return;
   case MESA_PRIM_QUAD_STRIP:
      v[0] = (tri >> 1) * 2u;
      if (tri & 1u) {
         v[1] = v[0] + 3u; v[2] = v[0] + 2u;
      } else {
         v[1] = v[0] + 1u; v[2] = v[0] + 3u;
      }
      return;
   default:				/* MESA_PRIM_TRIANGLES */
      v[0] = tri * 3u; v[1] = v[0] + 1u; v[2] = v[0] + 2u;
      return;
   }
}

/*
 * The provoking vertex of triangle `tri` of a `mode` primitive, in the
 * primitive's own vertex order (GL: last-vertex convention by default,
 * flatshade_first for the first; a quad's or polygon's provoking vertex is
 * the quad's/polygon's, not the sub-triangle's).  wc_hwtl_triangle() above
 * reorders corners for winding, so this is computed from the rule, not from
 * that order.
 */
static unsigned
wc_hwtl_provoking(enum mesa_prim mode, unsigned tri, bool first)
{
   switch (mode) {
   case MESA_PRIM_TRIANGLE_STRIP:
      return first ? tri : tri + 2u;
   case MESA_PRIM_TRIANGLE_FAN:
      return first ? tri + 1u : tri + 2u;
   case MESA_PRIM_POLYGON:
      /* GL: a polygon's provoking vertex is its FIRST under either
       * convention (piglit clipflat: 540 subtests). */
      return 0u;
   case MESA_PRIM_QUADS:
      /* This screen reports GL_QUADS_FOLLOW_PROVOKING_VERTEX_CONVENTION
       * false (the cap is unset), so a quad's provoking vertex is its LAST
       * under either convention -- what Mesa's draw module did for us. */
      return (tri >> 1) * 4u + 3u;
   case MESA_PRIM_QUAD_STRIP:
      return (tri >> 1) * 2u + 3u;
   default:				/* MESA_PRIM_TRIANGLES */
      return tri * 3u + (first ? 0u : 2u);
   }
}

/*
 * ABI 1.75: the corners of triangle `tri` for the Cougar flat bit -- the
 * provoking vertex rotated to `corner`, the one the bit colours the triangle
 * from.  A rotation keeps the winding.  Every split wc_hwtl_triangle makes
 * keeps the provoking vertex in each sub-triangle except the quad's, whose
 * first half (0,1,2) lacks corner 3: here a quad splits on the other
 * diagonal, (0,1,3) and (1,2,3), same winding.
 */
static void
wc_hwtl_flat_triangle(enum mesa_prim mode, unsigned tri, bool first,
                      unsigned corner, unsigned seq[3])
{
   const unsigned p = wc_hwtl_provoking(mode, tri, first);
   unsigned at, r[3], c;

   if (mode == MESA_PRIM_QUADS) {
      const unsigned q = (tri >> 1) * 4u;

      seq[0] = (tri & 1u) ? q + 1u : q;
      seq[1] = (tri & 1u) ? q + 2u : q + 1u;
      seq[2] = q + 3u;
   }
   for (at = 0; at < 3 && seq[at] != p; at++)
      ;
   if (at == 3 || at == corner)
      return;
   for (c = 0; c < 3; c++)
      r[(c + corner + 3u - at) % 3u] = seq[c];
   seq[0] = r[0]; seq[1] = r[1]; seq[2] = r[2];
}

/* A lit colour that depends on the normal and material alone: every light
 * directional, no attenuation, no spot, the viewer at infinity.  Then the
 * provoking vertex's normal replicated to the whole primitive lights every
 * vertex to exactly the provoking vertex's value -- GL_FLAT by construction. */
static bool
wildcat_vbuf_lighting_position_free(const struct wildcat_cs *cs)
{
   unsigned l;

   if (!cs->lighting.enabled)
      return true;
   if (cs->lighting.local_viewer)
      return false;
   for (l = 0; l < cs->lighting.count; l++)
      if (cs->lighting.lights[l].positional ||
          cs->lighting.lights[l].attenuated ||
          cs->lighting.lights[l].spot)
         return false;
   return true;
}

/* How many triangles `count` vertices of `mode` decompose into; 0 when the mode
 * is not one this path emits. */
static unsigned
wc_hwtl_triangle_count(enum mesa_prim mode, unsigned count)
{
   switch (mode) {
   case MESA_PRIM_TRIANGLES:
      return count / 3u;
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
   case MESA_PRIM_POLYGON:
      return count >= 3u ? count - 2u : 0u;
   case MESA_PRIM_QUADS:
      return (count / 4u) * 2u;
   case MESA_PRIM_QUAD_STRIP:
      return count >= 4u ? ((count / 2u) - 1u) * 2u : 0u;
   default:
      return 0u;
   }
}

static unsigned
wc_hwtl_resolve(const struct pipe_draw_info *info, const void *idx,
                unsigned start, int bias, unsigned seq)
{
   int64_t v;

   if (!info->index_size)
      return start + seq;
   switch (info->index_size) {
   case 1:
      v = ((const uint8_t *)idx)[start + seq];
      break;
   case 2:
      v = ((const uint16_t *)idx)[start + seq];
      break;
   default:
      v = ((const uint32_t *)idx)[start + seq];
      break;
   }
   v += bias;
   return v < 0 ? 0u : (unsigned)v;
}

/*
 * Whether every vertex the draw reads has w == 1, so a four-component
 * position array can go out as (x, y, z) beside the engine's own w = 1.
 * piglit_draw_rect* -- and with it a large share of Piglit -- draws with vec4
 * positions whose w is 1, which used to keep those draws off the engine.
 * Any other w (a projective object position) keeps the draw module, whose
 * clipper works in homogeneous space.  Its own function so the scan's locals
 * stay out of wildcat_hwtl_draw's frame (hwtl-draw-locals-not-free).
 */
static ATTRIBUTE_NOINLINE bool
wc_hwtl_position_w_is_one(const struct wc_hwtl_attr *a,
                          const struct pipe_draw_info *info, const void *idx,
                          const struct pipe_draw_start_count_bias *d,
                          unsigned max_index)
{
   unsigned k;

   for (k = 0; k < d->count; k++) {
      float in[4];
      unsigned vi = MIN2(wc_hwtl_resolve(info, idx, d->start, d->index_bias,
                                         k), max_index);

      if (!wc_hwtl_fetch(a, vi, in) || in[3] != 1.0f)
         return false;
   }
   return true;
}

/*
 * The fast packer: the common shape of a textured (or plain), unlit, smooth
 * triangle draw -- Quake III's entire world, most of Quake II -- packed by a
 * loop that decides NOTHING per vertex.  The general loop in
 * wildcat_hwtl_draw decides every alternative (units, passthrough, lit,
 * texgen, eye-space position, clamp, index width) per vertex and carries all
 * of their state across the loop; perf put 18.9% of Quake III's cycles in it
 * Here the shape is proved once per draw (the pack_fast test
 * in wildcat_hwtl_draw) and the loop is instantiated per index width, so a
 * vertex is: resolve the index, two texcoord loads, the colour (a constant,
 * four table lookups, or four loads), three position loads (two for a 2D
 * position, whose z packs as 0 exactly as in the general loop -- the 2D UI
 * shape: Dear ImGui's whole frame), and the packed stores.
 *
 * Its own function on purpose: these locals must not join
 * wildcat_hwtl_draw's frame (hwtl-draw-locals-not-free).  The layout is the
 * general loop's exactly: [s,t] for one 2D unit, then RGB(A), then x,y,z at
 * stride-3.  WILDCAT_PACK_FAST=0 routes every draw through the general loop.
 */

static bool
wildcat_pack_fast_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_PACK_FAST", true);
   return cached;
}

/*
 * Who clamps a vertex colour to [0,1] (GL_CLAMP_VERTEX_COLOR).
 *
 * The engine does, per vertex and before interpolation, on every routine
 * glwcclamp measured: 0x10 plain and textured, 0x1a/0x1b culled, the
 * textured fog output, two units' 0x20/0x22, user clip 0x24, and the STR
 * routine 0x20 of a 3D unit (docs/09-geometry-engine.md section 9.10.6).
 * The vendor never clamps on the host either: __TCColor4f_RGB@0013479c
 * copies the floats verbatim.  So the host clamp stays only where the
 * routine was not measured.
 *
 *   WILDCAT_COLOR_CLAMP unset or 2   that rule
 *   WILDCAT_COLOR_CLAMP=1            always clamp on the host (the old way)
 *   WILDCAT_COLOR_CLAMP=0            never: what glwcclamp runs to see the
 *                                    engine's own answer
 */
static unsigned
wildcat_color_clamp_mode(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = (int)debug_get_num_option("WILDCAT_COLOR_CLAMP", 2);
   return (unsigned)cached;
}

/* The general loop's clamp, as two single-sided selects (conditional moves
 * on sparc, no fcc branch; see col_needs_clamp in wildcat_hwtl_draw). */
static inline float
wc_clamp01(float v)
{
   v = v < 0.0f ? 0.0f : v;
   return v > 1.0f ? 1.0f : v;
}

#define WC_PACK_FAST_VERTEX(RESOLVE, CVI)                                   \
   do {                                                                     \
      uint32_t *o = &packed[n * stride];                                    \
      int64_t v64 = (int64_t)(RESOLVE) + f->bias;                           \
      unsigned vi = v64 < 0 ? 0u : (unsigned)v64;                           \
      const float *pp;                                                      \
      if (vi > f->max_index)                                                \
         vi = f->max_index;                                                 \
      if (f->tex_base) {                                                    \
         const float *tp = (const float *)(f->tex_base +                    \
                                           (size_t)vi * f->tex_stride);     \
         wildcat_pack_float(&o[0], tp[0]);                                  \
         wildcat_pack_float(&o[1], tp[1]);                                  \
         if (f->tex2_base) {                                                \
            const float *tq = (const float *)(f->tex2_base +                \
                                              (size_t)vi * f->tex2_stride); \
            wildcat_pack_float(&o[2], tq[0]);                               \
            wildcat_pack_float(&o[3], tq[1]);                               \
         }                                                                  \
      }                                                                     \
      switch (f->col_mode) {                                                \
      case 0:                                                               \
         wildcat_pack_float(&o[base + 0], f->flat[0]);                      \
         wildcat_pack_float(&o[base + 1], f->flat[1]);                      \
         wildcat_pack_float(&o[base + 2], f->flat[2]);                      \
         if (f->rgba)                                                       \
            wildcat_pack_float(&o[base + 3], f->flat[3]);                   \
         break;                                                             \
      case 1: {                                                             \
         const uint8_t *cp = f->col_base + (size_t)(CVI) * f->col_stride;      \
         wildcat_pack_float(&o[base + 0], wc_hwtl_unorm8[cp[0]]);           \
         wildcat_pack_float(&o[base + 1], wc_hwtl_unorm8[cp[1]]);           \
         wildcat_pack_float(&o[base + 2], wc_hwtl_unorm8[cp[2]]);           \
         if (f->rgba)                                                       \
            wildcat_pack_float(&o[base + 3], wc_hwtl_unorm8[cp[3]]);        \
         break;                                                             \
      }                                                                     \
      case 2: {                                                             \
         const uint8_t *cp = f->col_base + (size_t)(CVI) * f->col_stride;      \
         wildcat_pack_float(&o[base + 0], wc_hwtl_unorm8[cp[2]]);           \
         wildcat_pack_float(&o[base + 1], wc_hwtl_unorm8[cp[1]]);           \
         wildcat_pack_float(&o[base + 2], wc_hwtl_unorm8[cp[0]]);           \
         if (f->rgba)                                                       \
            wildcat_pack_float(&o[base + 3], wc_hwtl_unorm8[cp[3]]);        \
         break;                                                             \
      }                                                                     \
      case 3: {                                                             \
         const float *cp = (const float *)(f->col_base +                    \
                                           (size_t)(CVI) * f->col_stride);   \
         wildcat_pack_float(&o[base + 0], cp[0]);                           \
         wildcat_pack_float(&o[base + 1], cp[1]);                           \
         wildcat_pack_float(&o[base + 2], cp[2]);                           \
         if (f->rgba)                                                       \
            wildcat_pack_float(&o[base + 3], cp[3]);                        \
         break;                                                             \
      }                                                                     \
      case 4: {                                                             \
         const float *cp = (const float *)(f->col_base +                    \
                                           (size_t)(CVI) * f->col_stride);   \
         wildcat_pack_float(&o[base + 0], wc_clamp01(cp[0]));               \
         wildcat_pack_float(&o[base + 1], wc_clamp01(cp[1]));               \
         wildcat_pack_float(&o[base + 2], wc_clamp01(cp[2]));               \
         if (f->rgba)                                                       \
            wildcat_pack_float(&o[base + 3], wc_clamp01(cp[3]));            \
         break;                                                             \
      }                                                                     \
      case 5: {                                                             \
         const float *cp = (const float *)(f->col_base +                    \
                                           (size_t)(CVI) * f->col_stride);   \
         wildcat_pack_float(&o[base + 0], cp[0]);                           \
         wildcat_pack_float(&o[base + 1], cp[1]);                           \
         wildcat_pack_float(&o[base + 2], cp[2]);                           \
         if (f->rgba)                                                       \
            wildcat_pack_float(&o[base + 3], 1.0f);                         \
         break;                                                             \
      }                                                                     \
      default: {                                                            \
         const float *cp = (const float *)(f->col_base +                    \
                                           (size_t)(CVI) * f->col_stride);   \
         wildcat_pack_float(&o[base + 0], wc_clamp01(cp[0]));               \
         wildcat_pack_float(&o[base + 1], wc_clamp01(cp[1]));               \
         wildcat_pack_float(&o[base + 2], wc_clamp01(cp[2]));               \
         if (f->rgba)                                                       \
            wildcat_pack_float(&o[base + 3], 1.0f);                         \
         break;                                                             \
      }                                                                     \
      }                                                                     \
      pp = (const float *)(f->pos_base + (size_t)vi * f->pos_stride);       \
      wildcat_pack_float(&o[pos_off + 0], pp[0]);                           \
      wildcat_pack_float(&o[pos_off + 1], pp[1]);                           \
      wildcat_pack_float(&o[pos_off + 2], f->pos_2d ? 0.0f : pp[2]);        \
      n++;                                                                  \
   } while (0)

static void
wc_pack_fast_triangles(const struct wc_pack_fast *f, enum mesa_prim mode,
                       uint32_t *packed, unsigned first_tri, unsigned ntris)
{
   const unsigned base = f->tex_base ? (f->tex2_base ? 4u : 2u) : 0u;
   const unsigned stride = f->stride, pos_off = f->stride - 3u;
   const unsigned start = f->start;
   unsigned n = 0, t;

   switch (f->index_size) {
   case 0:
      for (t = 0; t < ntris; t++) {
         unsigned seq[3], c;
         wc_hwtl_triangle(mode, first_tri + t, seq);
         for (c = 0; c < 3; c++)
            WC_PACK_FAST_VERTEX(start + seq[c], vi);
      }
      break;
   case 1: {
      const uint8_t *idx = f->idx;
      for (t = 0; t < ntris; t++) {
         unsigned seq[3], c;
         wc_hwtl_triangle(mode, first_tri + t, seq);
         for (c = 0; c < 3; c++)
            WC_PACK_FAST_VERTEX(idx[start + seq[c]], vi);
      }
      break;
   }
   case 2: {
      const uint16_t *idx = f->idx;
      for (t = 0; t < ntris; t++) {
         unsigned seq[3], c;
         wc_hwtl_triangle(mode, first_tri + t, seq);
         for (c = 0; c < 3; c++)
            WC_PACK_FAST_VERTEX(idx[start + seq[c]], vi);
      }
      break;
   }
   default: {
      const uint32_t *idx = f->idx;
      for (t = 0; t < ntris; t++) {
         unsigned seq[3], c;
         wc_hwtl_triangle(mode, first_tri + t, seq);
         for (c = 0; c < 3; c++)
            WC_PACK_FAST_VERTEX(idx[start + seq[c]], vi);
      }
      break;
   }
   }
}


/*
 * GL_FLAT by replication, the general loop's rule (the flat block in
 * wildcat_hwtl_draw): the provoking vertex's colour at every corner of its
 * triangle.  Resolved once per triangle; unlit only, so there is no normal
 * to carry.  Its own loop so the smooth ones above stay as they were.
 */
static void
wc_pack_fast_triangles_flat(const struct wc_pack_fast *f, enum mesa_prim mode,
                            uint32_t *packed, unsigned first_tri,
                            unsigned ntris)
{
   const unsigned base = f->tex_base ? (f->tex2_base ? 4u : 2u) : 0u;
   const unsigned stride = f->stride, pos_off = f->stride - 3u;
   const unsigned start = f->start;
   unsigned n = 0, t;

   for (t = 0; t < ntris; t++) {
      unsigned seq[3], c, p, vc;
      int64_t p64;

      wc_hwtl_triangle(mode, first_tri + t, seq);
      p = start + wc_hwtl_provoking(mode, first_tri + t, f->flat_first);
      switch (f->index_size) {
      case 0: p64 = p; break;
      case 1: p64 = ((const uint8_t *)f->idx)[p]; break;
      case 2: p64 = ((const uint16_t *)f->idx)[p]; break;
      default: p64 = ((const uint32_t *)f->idx)[p]; break;
      }
      p64 += f->bias;
      vc = p64 < 0 ? 0u : (unsigned)p64;
      if (vc > f->max_index)
         vc = f->max_index;
      for (c = 0; c < 3; c++) {
         unsigned q = start + seq[c];

         switch (f->index_size) {
         case 0:
            WC_PACK_FAST_VERTEX(q, vc);
            break;
         case 1:
            WC_PACK_FAST_VERTEX(((const uint8_t *)f->idx)[q], vc);
            break;
         case 2:
            WC_PACK_FAST_VERTEX(((const uint16_t *)f->idx)[q], vc);
            break;
         default:
            WC_PACK_FAST_VERTEX(((const uint32_t *)f->idx)[q], vc);
            break;
         }
      }
   }
}

/*
 * A native quad list or quad strip packs its vertices in draw order:
 * `nv` of them from sequence position `first`.  Under GL_FLAT (quads only;
 * a strip shares vertices between quads) each quad's four corners carry
 * the quad's provoking vertex, its LAST under either convention -- see
 * wc_hwtl_provoking.  `first` is a multiple of four for quads.
 */
static ATTRIBUTE_NOINLINE void
wc_pack_fast_run(const struct wc_pack_fast *f, uint32_t *packed,
                 unsigned first, unsigned nv)
{
   const unsigned base = f->tex_base ? (f->tex2_base ? 4u : 2u) : 0u;
   const unsigned stride = f->stride, pos_off = f->stride - 3u;
   const unsigned start = f->start + first;
   unsigned n = 0, v;

   if (f->flat_shade) {
      unsigned vc = 0;

      for (v = 0; v < nv; v++) {
         unsigned q = start + v;

         if (!(v & 3u)) {
            unsigned p = q + 3u;
            int64_t p64;

            switch (f->index_size) {
            case 0: p64 = p; break;
            case 1: p64 = ((const uint8_t *)f->idx)[p]; break;
            case 2: p64 = ((const uint16_t *)f->idx)[p]; break;
            default: p64 = ((const uint32_t *)f->idx)[p]; break;
            }
            p64 += f->bias;
            vc = p64 < 0 ? 0u : (unsigned)p64;
            if (vc > f->max_index)
               vc = f->max_index;
         }
         switch (f->index_size) {
         case 0:
            WC_PACK_FAST_VERTEX(q, vc);
            break;
         case 1:
            WC_PACK_FAST_VERTEX(((const uint8_t *)f->idx)[q], vc);
            break;
         case 2:
            WC_PACK_FAST_VERTEX(((const uint16_t *)f->idx)[q], vc);
            break;
         default:
            WC_PACK_FAST_VERTEX(((const uint32_t *)f->idx)[q], vc);
            break;
         }
      }
      return;
   }
   switch (f->index_size) {
   case 0:
      for (v = 0; v < nv; v++)
         WC_PACK_FAST_VERTEX(start + v, vi);
      break;
   case 1: {
      const uint8_t *idx = f->idx;
      for (v = 0; v < nv; v++)
         WC_PACK_FAST_VERTEX(idx[start + v], vi);
      break;
   }
   case 2: {
      const uint16_t *idx = f->idx;
      for (v = 0; v < nv; v++)
         WC_PACK_FAST_VERTEX(idx[start + v], vi);
      break;
   }
   default: {
      const uint32_t *idx = f->idx;
      for (v = 0; v < nv; v++)
         WC_PACK_FAST_VERTEX(idx[start + v], vi);
      break;
   }
   }
}

#undef WC_PACK_FAST_VERTEX

/* ABI 1.72: wc_pack_fast_triangles or its packed form; at the end of the file.
 * Never inlined: see there. */
static ATTRIBUTE_NOINLINE void wc_pack_fast_dispatch(const struct wc_pack_fast *f,
                                  enum mesa_prim mode, uint32_t *packed,
                                  unsigned first_tri, unsigned ntris);

/*
 * softpipe_update_derived rebinds softpipe's software sampler tile caches on
 * SP_NEW_SAMPLER / SP_NEW_TEXTURE (and after any texture upload, via the
 * screen timestamp) -- work the native path never consumes, 4.3% of Quake
 * III's cycles (perf); what it does need is the fragment-shader
 * variant and the vertex layout.  So hold the sampler/texture bits back while
 * draws go native and hand them to softpipe before anything draws through it
 * (the fallback call sites below).  A FS/VS change makes softpipe rebind its
 * samplers anyway, so it flushes the deferral first.  WILDCAT_SP_DEFER=0
 * restores the every-draw update for an A/B.
 */
static bool
wildcat_sp_defer_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_SP_DEFER", true);
   return cached;
}

static void
wildcat_sp_update_derived_native(struct wildcat_vbuf_render *wvr,
                                 struct softpipe_context *sp, unsigned prim)
{
   if (wildcat_sp_defer_enabled()) {
      struct softpipe_screen *scr = softpipe_screen(sp->pipe.screen);

      /* softpipe's own timestamp check, done here so the bit it raises is
       * deferred with the others (it sees equal stamps afterwards). */
      if (sp->tex_timestamp != scr->timestamp) {
         sp->tex_timestamp = scr->timestamp;
         sp->dirty |= SP_NEW_TEXTURE;
      }
      if (sp->dirty & (SP_NEW_FS | SP_NEW_VS)) {
         sp->dirty |= wvr->sp_dirty_deferred;
         wvr->sp_dirty_deferred = 0;
      } else {
         wvr->sp_dirty_deferred |= sp->dirty & (SP_NEW_SAMPLER | SP_NEW_TEXTURE);
         sp->dirty &= ~(SP_NEW_SAMPLER | SP_NEW_TEXTURE);
      }
   }
   if (sp->dirty)
      softpipe_update_derived(sp, prim);
}

static void
wildcat_sp_restore_deferred(struct wildcat_vbuf_render *wvr)
{
   if (wvr->sp_dirty_deferred) {
      wvr->softpipe->dirty |= wvr->sp_dirty_deferred;
      wvr->sp_dirty_deferred = 0;
   }
}

/*
 * ABI 1.79: the states the projective (s, t, r, q) layout is taken in -- one
 * 2D unit, unlit, no texgen, unfogged, no user clip, multisampling or
 * polygon mode (the kernel's measured envelope).
 */
static bool
wildcat_hwtl_projective_ok(const struct wildcat_vbuf_render *wvr,
                           unsigned units, bool lit, uint32_t texgen_codes,
                           bool clip_hw, bool poly_hw)
{
   return units == 1 && !lit && !texgen_codes &&
          wvr->cs.projective_supported &&
          wvr->cs.texture.target == WC3C_TEX_TARGET_2D &&
          !wvr->fog_ok && !clip_hw && !wvr->cs.msaa_active && !poly_hw;
}

static void
wildcat_hwtl_fallback(struct wildcat_vbuf_render *wvr, const char *reason)
{
   /*
    * Report each DISTINCT reason once, not just the very first, and COUNT
    * every occurrence per reason for the atexit census.  One line for the
    * first fallback is actively misleading on a scene that falls back for
    * several different reasons: it names whichever draw happened to come first
    * -- typically a star field declining as "not a triangle-producing
    * primitive" -- and hides the reason behind the other ten thousand.  (An
    * earlier version short-circuited on "already warned once" before the
    * dedupe, so only the FIRST reason ever printed; planet's ~9600 lit
    * fallbacks hid behind its star field for a whole session.)
    *
    * Every caller passes a string literal, so comparing pointers is enough to
    * tell the reasons apart and costs nothing per draw.
    */
   unsigned i;

   wildcat_drops.hwtl_fallbacks++;
   for (i = 0; i < wc_hwtl_reason_n; i++)
      if (wc_hwtl_reason_str[i] == reason) {
         wc_hwtl_reason_count[i]++;
         if (wildcat_trace_enabled())
            break;
         return;
      }
   if (i == wc_hwtl_reason_n) {
      if (wc_hwtl_reason_n < WC_HWTL_REASONS) {
         wc_hwtl_reason_str[wc_hwtl_reason_n] = reason;
         wc_hwtl_reason_count[wc_hwtl_reason_n] = 1;
         wc_hwtl_reason_n++;
      } else {
         wc_hwtl_reason_other++;
      }
   }
   /*
    * "the draw module" is the usual destination, but NOT for a fogged draw: fog
    * cannot survive that path (no eye space), so wildcat_draw_vbo turns a
    * decline into a softpipe divert instead.  Say which one happened rather than
    * assert the common case.
    */
   mesa_logw("wildcat: hardware T&L declined for this draw (%s); it goes to %s "
             "instead (further draws with THIS reason are counted, not "
             "logged)\n", reason,
             wvr->fog_ok ? "softpipe, because fog cannot survive the draw "
                           "module" : "the draw module");
}

/*
 * Try to emit one draw entirely on the geometry engine.  Returns true when the
 * draw was emitted; false means nothing was submitted and the caller must run
 * the draw module.
 */
static bool
wildcat_hwtl_draw(struct wildcat_vbuf_render *wvr,
                  const struct pipe_draw_info *info,
                  const struct pipe_draw_start_count_bias *draw_one)
{
   struct softpipe_context *sp = wvr->softpipe;
   const struct pipe_rasterizer_state *rast = sp->rasterizer;
   const struct pipe_viewport_state *vp;
   struct draw_context *draw = sp->draw;
   struct wc_hwtl_slot pos = {0}, col = {0}, tex[2] = { {0}, {0} };
   struct wc_hwtl_attr pos_attr, col_attr, tex_attr[2], tex_attr2[2];
   struct wc_hwtl_attr nrm_attr;
   /* The second-input matrices live in the cache entry (hit or fill); this
    * only points at them, so an ordinary draw carries nothing extra. */
   const float (*tex_a2)[4][4] = NULL;
   bool any_two;
   /* ABI 1.44 */
   const struct wc_vs_semantics *sem = NULL;
   struct wc3c_lighting_state light;
   bool lit = false, lit_attr = false;
   float cur_normal[3] = { 0.0f, 0.0f, 1.0f }, normal_scale = 1.0f;
   /* RAW unless a lit draw's reader asked for the CPU normal (a texgen
    * draw always sends the raw normal -- its transform is the engine's own
    * normal-matrix register). */
   unsigned lit_normal_mode = WC_LIT_N_RAW;
   bool pos_eye = false;	/* positions leave the packer in eye space */
   /* ABI 1.50: the verified texgen verdict this draw takes (0 = none). */
   uint32_t texgen_codes = 0;
   /* ABI 1.80: 1 = object-linear planes, 2 = a live texture matrix. */
   unsigned linear_texgen = 0;
   /* ABI 1.91: the unit whose coordinate the engine generates (1 only beside
    * a second unit). */
   unsigned texgen_unit = 0;
   float linear_planes[4][4], linear_matrix[16];
   /* ABI 1.77: the lighting was read in eye space for texgen beside it;
    * texgen_state_ok: the per-draw state lets the texgen path run. */
   bool lit_texgen_form = false, texgen_state_ok;
   struct wildcat_vbuf_map map;
   unsigned target_width, target_height;
   struct wc3c_fragment_state fragment;
   float hw[16], ascale[3], aoffset[3], flat[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
   const void *idx = NULL;
   unsigned nin, ntris, emitted = 0, stride = 0, texcoords = 0;
   unsigned max_index = UINT_MAX, i, j;
   int pos_slot, col_slot, tex_slot[2];
   unsigned units;
   bool flip_y, textured, rgba = false, cull_on, cull_front, front_ccw;
   bool pos_is_2d, col_is_constant, col_is_passthrough, col_needs_clamp;
   bool tex_is_passthrough[2], tex_fast2f[2];
   bool pack_fast = false;
   struct wc_pack_fast *const pf = &wvr->pack_fast_state;
   /* GL_FLAT by replication: the provoking vertex's normal and tracked colour
    * packed at every corner (see the flat block below). */
   bool flat_replicate = false;
   /* ABI 1.75: GL_FLAT by the Cougar bit instead (wildcat_hw_flat_mode);
    * hw_flat_ok is "the bit may serve this draw", hw_flat "it does". */
   bool hw_flat_ok, hw_flat = false;
   bool clip_hw;
   bool poly_hw;
   bool ngon_hw;
   /* A filled quad list or quad strip packed natively (WC3C_CMD_PRIM_*). */
   uint32_t nat_class = 0;
   /* ABI 1.84: the general packer's native quad class (lit quads). */
   uint32_t gen_class = 0;
   unsigned gen_unit = 3, gen_total = 0, gen_first = 0;

   if (!wvr->cs.hwtl_supported) {
      wildcat_hwtl_fallback(wvr, "the kernel has no ABI 1.16 HW_TNL feature");
      return false;
   }
   if (!rast || !sp->velems || !sp->vs || sp->gs || sp->num_so_targets) {
      wildcat_hwtl_fallback(wvr, "geometry shader, stream output or no state");
      return false;
   }
   /*
    * Occlusion and pipeline-statistics queries are counted by the draw module
    * and by softpipe's quad pipeline, neither of which runs here.  Bypassing
    * them would return silently wrong counts, so keep those draws on the
    * software path.
    */
   if (sp->active_query_count || sp->active_statistics_queries) {
      wildcat_hwtl_fallback(wvr, "a query is counting this draw");
      return false;
   }
   /*
    * State the geometry engine either cannot do or that the draw module is
    * still doing for us.  Flat shading in particular needs draw's primitive
    * decomposition and provoking-vertex preservation; the vbuf backend then
    * makes each independent primitive's packed colour constant.
    */
   /*
    * ABI 1.42: user clip planes go to the geometry engine's routine 0x24 --
    * triangles only, six planes, no multisampling -- and the planes are
    * re-expressed below once the transform is known.  Anything else keeps the
    * draw module's clipper.
    */
   clip_hw = rast->clip_plane_enable != 0 && wvr->cs.user_clip_supported &&
             wildcat_user_clip_enabled() &&
             !(rast->clip_plane_enable & ~0x3fu) && !wvr->cs.msaa_active;
   /* The draw module preserves each GL edge flag while decomposing an
    * unfilled polygon.  The HWTL packer has no edge-flag attribute, so its
    * polygon-mode path would draw suppressed boundary edges. */
   if (draw->vs.edgeflag_output &&
       (rast->fill_front != PIPE_POLYGON_MODE_FILL ||
        rast->fill_back != PIPE_POLYGON_MODE_FILL)) {
      wildcat_hwtl_fallback(wvr, "an unfilled polygon has edge flags");
      return false;
   }
   /*
    * ABI 1.43: an unfilled polygon mode stays on the geometry engine when the
    * primitive is a triangle list/strip/fan (every edge of every triangle is
    * drawn, so the list decomposition below is exact), with no clipping or
    * multisampling and no point smoothing under a POINT face.  Quads, quad
    * strips and polygons must not draw their diagonals: they need the
    * vendor's native begin words / GL_POLYGON routine 0x25, which are not in
    * this ABI, so they keep the draw module's unfilled stage.  Two-sided
    * modes beside a 3D/cube target or two units go there too, decided once
    * the texture state is known.
    */
   poly_hw = (rast->fill_front != PIPE_POLYGON_MODE_FILL ||
              rast->fill_back != PIPE_POLYGON_MODE_FILL) &&
             wvr->cs.polygon_mode_supported && wildcat_polygon_mode_enabled() &&
             !rast->clip_plane_enable && !wvr->cs.msaa_active &&
             (info->mode == MESA_PRIM_TRIANGLES ||
              info->mode == MESA_PRIM_TRIANGLE_STRIP ||
              info->mode == MESA_PRIM_TRIANGLE_FAN) &&
             /* ABI 1.78: point smoothing under a POINT face */
             !(rast->point_smooth && !wvr->cs.smooth_point_face_supported &&
               (rast->fill_front == PIPE_POLYGON_MODE_POINT ||
                rast->fill_back == PIPE_POLYGON_MODE_POINT));
   /*
    * ABI 1.51: unfilled quads, quad strips and polygons go NATIVE with the
    * vendor's begin headers (and routine 0x25 for the polygon), so their
    * edges come out without diagonals -- the reason they used to need the
    * draw module's unfilled stage.  Held to the wc3dngon-measured contract:
    * a LINE or POINT face (ABI 1.89: the faces may differ), untextured
    * (checked below once the texture is synced), unlit, unfogged, smooth,
    * and the whole primitive in ONE packet (a batch split would need the
    * vendor's edge flags).
    */
   ngon_hw = (rast->fill_front != PIPE_POLYGON_MODE_FILL ||
              rast->fill_back != PIPE_POLYGON_MODE_FILL) &&
             /* ABI 1.89: differing faces (both raster blocks; the
              * polygon's 0x25 whenever either face is not FILL) */
             (rast->fill_front == rast->fill_back ||
              wvr->cs.ngon_faces_supported) &&
             wvr->cs.ngon_supported && wildcat_ngon_enabled() &&
             wvr->cs.polygon_mode_supported && wildcat_polygon_mode_enabled() &&
             !rast->clip_plane_enable && !wvr->cs.msaa_active &&
             !wvr->fog_ok &&
             /* GL_FLAT rides the same per-primitive colour-uniformity check
              * the triangle path uses (wc_hwtl_triangle knows these modes,
              * so the check below covers every corner of every quad). */
             /* ABI 1.78 smooths a POINT face on the cull-class routine;
              * GL_POLYGON's routine 0x25 is a different image */
             !(rast->point_smooth &&
               (rast->fill_front == PIPE_POLYGON_MODE_POINT ||
                rast->fill_back == PIPE_POLYGON_MODE_POINT) &&
               (!wvr->cs.smooth_point_face_supported ||
                info->mode == MESA_PRIM_POLYGON)) &&
             (info->mode == MESA_PRIM_QUADS ?
              (draw_one->count >= 4u && draw_one->count % 4u == 0 &&
               draw_one->count <= 508u) :
              info->mode == MESA_PRIM_QUAD_STRIP ?
              (draw_one->count >= 4u && draw_one->count % 2u == 0 &&
               draw_one->count <= 510u) :
              info->mode == MESA_PRIM_POLYGON ?
              (draw_one->count >= 3u && draw_one->count <= 511u) : false);
   poly_hw = poly_hw || ngon_hw;
   /*
    * GL_POLYGON_OFFSET_LINE / _POINT on an unfilled face.  The engine's
    * generated edges and vertices rasterize with the Cougar line / point
    * registers, whose offset bits no stream arms yet, so the engine draws them
    * unoffset (glwcoffset `line` / `point`: 0 LSB).  The draw module offsets
    * the triangle before its unfilled stage splits it, so it goes there.  Both
    * factor and units zero is GL's no-op, as the vendor reads it
    * (__C3ValidateRasterizationRegisters@00102f30 arms nothing then).
    */
   if (poly_hw && (rast->offset_scale != 0.0f || rast->offset_units != 0.0f) &&
       ((rast->offset_line &&
         (rast->fill_front == PIPE_POLYGON_MODE_LINE ||
          rast->fill_back == PIPE_POLYGON_MODE_LINE)) ||
        (rast->offset_point &&
         (rast->fill_front == PIPE_POLYGON_MODE_POINT ||
          rast->fill_back == PIPE_POLYGON_MODE_POINT)))) {
      wildcat_hwtl_fallback(wvr, "polygon offset on a LINE or POINT face");
      return false;
   }
   if (rast->rasterizer_discard || rast->clip_halfz ||
       (rast->clip_plane_enable && !clip_hw) ||
       ((rast->fill_front != PIPE_POLYGON_MODE_FILL ||
         rast->fill_back != PIPE_POLYGON_MODE_FILL) && !poly_hw)) {
      wildcat_hwtl_fallback(wvr, "polygon mode, user clip planes "
                            "or rasterizer discard");
      return false;
   }
   if (info->instance_count != 1 || info->primitive_restart) {
      wildcat_hwtl_fallback(wvr, "instancing or primitive restart");
      return false;
   }
   /* The bit is measured on filled faces only: an unfilled face's edges and
    * points come from the engine, whose choice of colour under the bit is
    * unmeasured. */
   hw_flat_ok = rast->flatshade && wvr->cs.flat_shade_supported &&
                wildcat_hw_flat_mode() != 0 && !poly_hw &&
                rast->fill_front == PIPE_POLYGON_MODE_FILL &&
                rast->fill_back == PIPE_POLYGON_MODE_FILL;
   hw_flat = hw_flat_ok && wildcat_hw_flat_mode() == 2;
   ntris = wc_hwtl_triangle_count(info->mode, draw_one->count);
   if (!ntris) {
      wildcat_hwtl_fallback(wvr, "not a triangle-producing primitive");
      return false;
   }

   /* Texture state first: it decides the vertex layout, exactly as it does on
    * the draw-module path (see wildcat_vbuf_get_vertex_info). */
   {
      int64_t t0 = os_time_get_nano();

      /* wvr->prim belongs to the draw module's last batch; this path never goes
       * through set_primitive, and wc_hwtl_triangle_count above has already
       * established that this draw becomes a triangle list. */
      wildcat_vbuf_sync_texture(wvr, MESA_PRIM_TRIANGLES);
      wildcat_drops.tex_sync_ns += os_time_get_nano() - t0;
   }
   /* A draw-module batch may have left the projective layout chosen. */
   wildcat_cs_set_projective(&wvr->cs, false);
   textured = wildcat_cs_textured(&wvr->cs);
   texcoords = wildcat_vbuf_texcoord_count(wvr);
   units = wildcat_cs_units(&wvr->cs);
   /*
    * Differing polygon modes beside a 3D/cube target or two units would run
    * the complex class's culled routine 0x22, which draws them
    * nondeterministically (glwcpoly twosided3d / twosided2u: the same draw
    * right in one run and taking the previous faces' modes in the next).
    * wildcat_cs_begin refuses the pair, and a refusal there drops the draw,
    * so it must not get that far: the draw module's unfilled stage serves it.
    */
   if (poly_hw && rast->fill_front != rast->fill_back &&
       (units == 2u ||
        (textured && wvr->cs.texture.target != WC3C_TEX_TARGET_2D))) {
      wildcat_hwtl_fallback(wvr, "differing polygon modes beside a 3D/cube "
                            "target or two units");
      return false;
   }
   /* ABI 1.51: the n-gon contract is untextured (the wc3dngon-measured
    * class); with a texture bound the draw keeps the unfilled stage. */
   if (ngon_hw && textured) {
      wildcat_hwtl_fallback(wvr, "a textured unfilled n-gon (native n-gons "
                            "are untextured; the draw module decomposes)");
      return false;
   }
   /*
    * Pass R1 closed one textured-fog selector state: pre-lit colour, one
    * ordinary 2D unit, output function 0xbf.  ABI 1.41 adds one 3D or cube
    * unit on the same producer -- __TC3ValidateFunctions@00139acc's fog arms
    * never read the target, and the Solaris device libraries encode the same
    * 0xbc + 2*textured + (lit||fog) rule.  Two units stay declined: the
    * vendor rewrites a depth-tested two-unit fogged draw's vertex-mode target
    * to 0x70000 for a single-level equal-filter unit-0 texture, and that
    * stream has not been measured.  Decline before opening the stream; the
    * caller then clears fog_ok and sends the whole draw to softpipe.
    */
   if (wvr->fog_ok && textured &&
       ((units != 1u && !wvr->cs.two_unit_fog_supported) ||
        (units == 1u &&
         wvr->cs.texture.target != WC3C_TEX_TARGET_2D &&
         !wvr->cs.fog_texture_targets_supported))) {
      wildcat_hwtl_fallback(wvr,
         units != 1u ? "fog with two texture units on a kernel without ABI 1.53" :
         "fog with a 3D/cube texture on a kernel without ABI 1.41");
      return false;
   }
   /*
    * TWO UNITS AND CULLING NEED ABI 1.27.
    *
    * The per-attribute stream is the only one that carries two coordinate sets,
    * and its position command's execution routine is 0x20 without culling and
    * 0x22 with it (__TC3VertexFunctionTable[0x84] and [0x8c]).  A 1.26 kernel
    * pins 0x20 and refuses anything else, so there the draw goes to the draw
    * module, which culls on the CPU and leaves the hardware cull off
    * (wildcat_vbuf_draw_elements sets wildcat_cs_set_cull false) -- the right
    * picture without hardware T&L, which cost 38859 Quake III draws a run.
    */
   if (units == 2 && sp->rasterizer->cull_face != PIPE_FACE_NONE &&
       !wvr->cs.two_unit_cull_supported) {
      wildcat_hwtl_fallback(wvr, "two texture units with backface culling needs "
                            "ABI 1.27 (this kernel pins the non-culling "
                            "execution routine)");
      return false;
   }

   /*
    * Probe the shader, unless the last probe still applies.  Everything the
    * recovered maps depend on is in the key; see struct wc_hwtl_cache.
    */
   {
      struct wc_hwtl_key key = {0};
      const struct draw_buffer_info *cb =
         &draw->pt.user.constants[MESA_SHADER_VERTEX][0];

      key.vs = draw->vs.vertex_shader;
      if (draw->vs.vertex_shader) {
         const struct draw_vertex_shader *dvs = draw->vs.vertex_shader;

         key.vs_tokens = dvs->state.tokens;
         key.vs_shape = (dvs->info.num_inputs & 0xffu) |
            ((dvs->info.num_outputs & 0xffu) << 8) |
            ((dvs->info.num_instructions & 0xffffu) << 16);
      }
      key.cptr = cb->ptr;
      key.csize = cb->size;
      key.clamp = rast->clamp_vertex_color;
      /* Both units, because both coordinate maps are recovered by the probe and
       * both are keyed on the same shader.  Packed rather than a second field:
       * the key is compared field by field just below. */
      key.tex_unit = wvr->texture_unit[0] | (units == 2 ?
                        0x100u | (wvr->texture_unit[1] << 4) : 0u);
      if (cb->ptr && cb->size && cb->size <= WC_HWTL_MAX_CONST_BYTES)
         key.chash = wc_hwtl_hash(cb->ptr, cb->size);

      if (key.csize <= WC_HWTL_MAX_CONST_BYTES) {
         for (unsigned w = 0; w < WC_HWTL_CACHE_WAYS; w++) {
            struct wc_hwtl_cache *c = &wvr->hwtl_cache[w];

            if (!c->key.valid || c->key.vs != key.vs ||
                c->key.vs_tokens != key.vs_tokens ||
                c->key.vs_shape != key.vs_shape ||
                c->key.cptr != key.cptr || c->key.csize != key.csize ||
                c->key.chash != key.chash || c->key.clamp != key.clamp ||
                c->key.tex_unit != key.tex_unit)
               continue;
            nin = c->nin;
            pos = c->pos;
            col = c->col;
            tex[0] = c->tex[0];
            tex[1] = c->tex[1];
            tex_a2 = c->tex_a2;
            pos_slot = c->pos_slot;
            col_slot = c->col_slot;
            tex_slot[0] = c->tex_slot[0];
            tex_slot[1] = c->tex_slot[1];
            /* ABI 1.50: the texgen verdict and matrices are read from the
             * entry after `probed:`, so the fill pointer must name the HIT
             * entry too, not the last miss's. */
            wvr->hwtl_fill = c;
            wildcat_drops.hwtl_probe_hits++;
            goto probed;
         }
      }
      /* Miss: take the next way round-robin.  valid stays false until the probe
       * has passed, so a fallback below leaves the way empty rather than
       * poisoned. */
      wvr->hwtl_fill = &wvr->hwtl_cache[wvr->hwtl_victim];
      wvr->hwtl_victim = (wvr->hwtl_victim + 1u) % WC_HWTL_CACHE_WAYS;
      wvr->hwtl_fill->key = key;
      wvr->hwtl_fill->key.valid = false;
   }

   /*
    * ABI 1.50: a recognized-texgen output slot is exempt from the probe's
    * finite check (its NaN on the zero vertex is structural); everything
    * else keeps the old rule.  sem is looked up early for exactly this.
    */
   sem = wc_vs_semantics_find(wvr, draw->vs.vertex_shader ?
                              draw->vs.vertex_shader->state.tokens : NULL);
   wvr->hwtl_nan_ok_slot = -1;
   if (sem && sem->texgen_codes && sem->texgen_out >= 0) {
      int s = draw_find_shader_output(draw, TGSI_SEMANTIC_TEXCOORD,
                                      (unsigned)sem->texgen_out);

      if (s < 0)
         s = draw_find_shader_output(draw, TGSI_SEMANTIC_GENERIC,
                                     (unsigned)sem->texgen_out);
      wvr->hwtl_nan_ok_slot = s;
   }

   /*
    * Recover the maps: READ them out of the tokens if the program is one the
    * recogniser knows, otherwise interpret it.  See wc_hwtl_recognise().
    *
    * `verify` is the first sighting of a recognised program: BOTH run, and the
    * read is believed only once it has reproduced the interpreter.
    */
   {
      struct wc_hwtl_prog prog;
      struct wc_hwtl_checked *checked = NULL;
      bool read = false, verify = false;

      if (wildcat_hwtl_read_enabled()) {
         checked = wc_hwtl_checked_find(wvr, wvr->hwtl_fill->key.vs_tokens,
                                        wvr->hwtl_fill->key.vs_shape);
         if (checked && checked->trusted && checked->skel.valid) {
            /* A trusted program: its skeleton and this draw's constants. */
            read = wc_hwtl_prog_rebuild(draw, sem, wvr->coord_index,
                                        wvr->hwtl_lit_mvp, &checked->skel,
                                        &prog);
         } else if (!checked &&
                    (wc_hwtl_recognise(draw, &prog) ||
                     (wildcat_hwtl_read_lit_enabled() &&
                      wc_hwtl_recognise_lit(draw, sem, wvr->coord_index,
                                            wvr->hwtl_lit_mvp, &prog)))) {
            /* First sighting: both run, and the read must agree. */
            read = verify = true;
         }
         /* A poisoned program is interpreted, as before. */
      }

      if (!read || verify) {
         nin = wc_hwtl_run_probe(wvr);
         if (!nin) {
            wildcat_hwtl_fallback(wvr, "the vertex shader cannot be probed");
            return false;
         }
         wildcat_drops.hwtl_probes++;
      } else {
         nin = prog.nin;
         wildcat_drops.hwtl_reads++;
      }

      pos_slot = draw_find_shader_output(draw, TGSI_SEMANTIC_POSITION, 0);
      col_slot = draw_find_shader_output(draw, TGSI_SEMANTIC_COLOR, 0);
      if (col_slot < 0)
         col_slot = draw_find_shader_output(draw, TGSI_SEMANTIC_BCOLOR, 0);
      /* Recovered whether or not texturing is on, so `textured` need not be
       * part of the cache key; it only decides whether the result is used. */
      for (i = 0; i < 2; i++) {
         unsigned index = wvr->coord_index[i];

         tex_slot[i] = draw_find_shader_output(draw, TGSI_SEMANTIC_TEXCOORD,
                                               index);
         if (tex_slot[i] < 0)
            tex_slot[i] = draw_find_shader_output(draw, TGSI_SEMANTIC_GENERIC,
                                                  index);
      }

      if (!read || verify) {
         if (pos_slot >= 0 && (unsigned)pos_slot < WC_HWTL_MAX_OUT)
            wc_hwtl_extract(wvr, nin, (unsigned)pos_slot, 0, &pos, NULL);
         /* Check set 1 for colour: it is the clamped output. */
         if (col_slot >= 0 && (unsigned)col_slot < WC_HWTL_MAX_OUT)
            wc_hwtl_extract(wvr, nin, (unsigned)col_slot,
                            rast->clamp_vertex_color ? 1u : 0u, &col, NULL);
         for (i = 0; i < 2; i++)
            if (tex_slot[i] >= 0 && (unsigned)tex_slot[i] < WC_HWTL_MAX_OUT)
               wc_hwtl_extract(wvr, nin, (unsigned)tex_slot[i], 0, &tex[i],
                               wvr->hwtl_fill->tex_a2[i]);
      }

      if (verify) {
         /*
          * The recogniser's own check vertices.  Every map this draw will use
          * has to come out of the constant buffer the same as the interpreter
          * computed it, or the program is poisoned and keeps being
          * interpreted for the life of this context.
          *
          * nin is compared too: it is the input count the fetch loop indexes
          * with, so a disagreement there is as much a wrong answer as a wrong
          * matrix.
          */
         bool agree = prog.nin == nin &&
                      wc_hwtl_agrees(&prog, pos_slot, &pos) &&
                      (prog.lit || wc_hwtl_agrees(&prog, col_slot, &col)) &&
                      wc_hwtl_agrees(&prog, tex_slot[0], &tex[0]) &&
                      wc_hwtl_agrees(&prog, tex_slot[1], &tex[1]);

         wc_hwtl_checked_add(wvr, wvr->hwtl_fill->key.vs_tokens,
                             wvr->hwtl_fill->key.vs_shape, agree, &prog);
         if (agree) {
            wildcat_drops.hwtl_verified++;
         } else {
            wildcat_drops.hwtl_read_rejected++;
            mesa_logw("wildcat: the vertex-program reader disagreed with the "
                      "interpreter for this shader; it will be interpreted "
                      "(please report the WILDCAT_DUMP_VS=1 output)\n");
         }
      } else if (read) {
         wc_hwtl_prog_slot(&prog, pos_slot, &pos);
         wc_hwtl_prog_slot(&prog, col_slot, &col);
         wc_hwtl_prog_slot(&prog, tex_slot[0], &tex[0]);
         wc_hwtl_prog_slot(&prog, tex_slot[1], &tex[1]);
      }
   }

   if (pos_slot < 0 || (unsigned)pos_slot >= WC_HWTL_MAX_OUT || !pos.present ||
       !pos.linear || pos.two) {
      wildcat_hwtl_fallback(wvr, "position is not an affine function of one "
                            "vertex attribute");
      return false;
   }
   /*
    * ABI 1.44: a lit program's colour output is the engine's to compute, so
    * it is not held to the affine test; the vertex colour goes out raw (it is
    * the material under GL_COLOR_MATERIAL) with the normal beside it.
    */
   sem = wc_vs_semantics_find(wvr, draw->vs.vertex_shader ?
                              draw->vs.vertex_shader->state.tokens : NULL);
   lit = sem && sem->lit && wvr->cs.lighting_supported &&
         wildcat_lighting_enabled();
   if (!lit && col_slot >= 0 && (!col.present || col.two)) {
      wildcat_hwtl_fallback(wvr, "the colour output is not affine");
      return false;
   }

   {
      struct wc_hwtl_cache *e = wvr->hwtl_fill;

      e->pos = pos;
      e->col = col;
      e->tex[0] = tex[0];
      e->tex[1] = tex[1];
      /* tex_a2 was written into this entry by the extractor above. */
      e->nin = nin;
      e->pos_slot = pos_slot;
      e->col_slot = col_slot;
      e->tex_slot[0] = tex_slot[0];
      e->tex_slot[1] = tex_slot[1];
      /*
       * ABI 1.50: the texgen verdict is part of the entry -- the key hashes
       * the constant buffer, so a hit serves these exact matrices.  Zero
       * means "probed, and texgen is not taken" (unrecognized shape, or the
       * numeric verify disagreed with the interpreter).  Only meaningful on
       * the probe path: hwtl_out holds this probe's interpreter answers.
       */
      e->texgen_codes = 0;
      if (sem && sem->texgen_codes &&
          (!lit || (wvr->cs.lit_texgen_supported &&
                    wildcat_lit_texgen_mode())) &&
          wvr->cs.texgen_supported && wvr->hwtl_nan_ok_slot >= 0) {
         const struct draw_buffer_info *cbv =
            &draw->pt.user.constants[MESA_SHADER_VERTEX][0];

         if (cbv->ptr && cbv->size)
            e->texgen_codes =
               wc_hwtl_texgen_verify(wvr, sem, (const float *)cbv->ptr,
                                     cbv->size / 16u, nin,
                                     wvr->hwtl_nan_ok_slot, e->texgen_it,
                                     e->texgen_mv, e->texgen_cur);
         if (wildcat_trace_enabled())
            mesa_logw("wildcat: texgen shape codes %08x out %d %s the "
                      "interpreter check%s\n", sem->texgen_codes,
                      sem->texgen_out,
                      e->texgen_codes ? "PASSED" : "FAILED",
                      sem->texgen_normalize ? " (GL_NORMALIZE: stays CPU)" :
                      "");
      }
      e->key.valid = true;
      wc_hwtl_dump_vs(draw, e);
   }

probed:
   /* The probe path recovered its maps into the fill entry; the hit path
    * pointed here at its own entry above. */
   if (!tex_a2)
      tex_a2 = wvr->hwtl_fill->tex_a2;
   if (!sem) {
      sem = wc_vs_semantics_find(wvr, draw->vs.vertex_shader ?
                                 draw->vs.vertex_shader->state.tokens : NULL);
      lit = sem && sem->lit && wvr->cs.lighting_supported &&
            wildcat_lighting_enabled();
   }
   /*
    * ABI 1.50: the states the texgen path allows -- exactly the ones the
    * kernel refuses beside texgen, so a recognized shape in a hostile state
    * goes to the interpreter instead of being dropped at begin.  Decided
    * before the lighting is read because ABI 1.77 reads a lit draw's lights
    * in eye space when texgen will run beside them.
    */
   /* ABI 1.91: beside a second unit, either unit may be the generated one. */
   if (units == 2u && sem && sem->texgen_codes &&
       (int)wvr->coord_index[1] == sem->texgen_out)
      texgen_unit = 1;
   texgen_state_ok = sem && sem->texgen_codes &&
       wvr->hwtl_fill->texgen_codes && wvr->cs.texgen_supported &&
       wildcat_texgen_enabled() &&
       textured &&
       (units == 1 ||
        /* ABI 1.91: two 2D units -- unlit, unfogged, no clipping or
         * multisampling */
        (units == 2 && wvr->cs.two_unit_texgen_supported && !lit &&
         !wvr->fog_ok && !clip_hw && !wvr->cs.msaa_active &&
         wvr->cs.texture.target == WC3C_TEX_TARGET_2D)) &&
       (int)wvr->coord_index[texgen_unit] == sem->texgen_out &&
       tex_slot[texgen_unit] >= 0 &&
       (wvr->cs.texture.target == WC3C_TEX_TARGET_2D ||
        wvr->cs.texture.target == WC3C_TEX_TARGET_CUBE) &&
       /* A cube lookup consumes r: it must be generated, not the dummy. */
       (wvr->cs.texture.target != WC3C_TEX_TARGET_CUBE ||
        ((sem->texgen_codes >> 16) & 0xffu) != 0xa8u) &&
       /* The engine generates RAW GL coordinates: any sampler-side coord
        * rescale (NPOT, subimage) would be skipped, so require identity. */
       wvr->tex_s_scale[texgen_unit] == 1.0f &&
       wvr->tex_s_bias[texgen_unit] == 0.0f &&
       wvr->tex_t_scale[texgen_unit] == 1.0f &&
       wvr->tex_t_bias[texgen_unit] == 0.0f &&
       wvr->tex_r_scale[texgen_unit] == 1.0f &&
       wvr->tex_r_bias[texgen_unit] == 0.0f &&
       /* ABI 1.81: fog beside unlit texgen */
       (!wvr->fog_ok || (wvr->cs.texgen_fog_supported && !lit)) &&
       /* ABI 1.82: multisampling beside unlit texgen */
       (!wvr->cs.msaa_active || (wvr->cs.texgen_msaa_supported && !lit)) &&
       /* ABI 1.83: user clip planes beside unlit texgen */
       (!clip_hw || (wvr->cs.texgen_clip_supported && !lit)) &&
       rast->fill_front == PIPE_POLYGON_MODE_FILL &&
       rast->fill_back == PIPE_POLYGON_MODE_FILL &&
       (sem->in_normal >= 0 || sem->cur_normal >= 0);
   if (lit) {
      const struct draw_buffer_info *cb =
         &draw->pt.user.constants[MESA_SHADER_VERTEX][0];
      const char *why = "lighting";

      const bool lit_fog = wvr->fog_ok && wvr->cs.lit_fog_supported &&
                           wildcat_lit_fog_enabled();
      /* ABI 1.77: texgen will run beside these lights (one 2D unit),
       * so they are read in eye space. */
      const int texgen_form = texgen_state_ok &&
         wvr->cs.texture.target == WC3C_TEX_TARGET_2D &&
         wvr->cs.lit_texgen_supported ? wildcat_lit_texgen_mode() : 0;

      lit_texgen_form = texgen_form != 0;

      wvr->lit_pos_eye = false;
      if (!cb->ptr || !cb->size ||
          !wildcat_vbuf_read_lighting(sem, cb->ptr, cb->size / 16u,
                                      wvr->cs.lighting_complex_supported &&
                                      wildcat_lighting_complex_enabled(),
                                      lit_fog, texgen_form, &light,
                                      wvr->lit_nm,
                                      &wvr->lit_normal_mode, wvr->lit_mv,
                                      wvr->lit_mvi, &wvr->lit_pos_eye,
                                      &why)) {
         wildcat_hwtl_fallback(wvr, why);
         return false;
      }
      if (light.count > WC3C_MAX_LIGHTS_ABI_1_75 &&
          !wvr->cs.lights32_supported) {
         wildcat_hwtl_fallback(wvr, "more than 8 lights without the "
                               "kernel's 32-light table (ABI 1.76)");
         return false;
      }
      if (sem->in_normal < 0 && sem->cur_normal < 0) {
         wildcat_hwtl_fallback(wvr, "a lit program with no normal source");
         return false;
      }
      /*
       * The states the kernel refuses beside lighting; declined here so the
       * draw goes to the interpreter instead of being dropped at begin.
       * ABI 1.74 admits fog (a fogged decline goes to softpipe, not the
       * interpreter -- the draw module has no eye space).
       */
      if ((wvr->fog_ok && !lit_fog) || clip_hw || wvr->cs.msaa_active ||
          units == 2 ||
          (textured && wvr->cs.texture.target != WC3C_TEX_TARGET_2D) ||
          rast->fill_front != PIPE_POLYGON_MODE_FILL ||
          rast->fill_back != PIPE_POLYGON_MODE_FILL) {
         wildcat_hwtl_fallback(wvr, wvr->fog_ok && !lit_fog ?
                               "lighting beside fog (no ABI 1.74 kernel, or "
                               "WILDCAT_LIT_FOG=0)" :
                               "lighting beside clipping, multisampling, two "
                               "units, a 3D/cube target or an unfilled "
                               "polygon mode");
         return false;
      }
      /*
       * GL_FLAT by replication needs the primitive's lit colour to be
       * the provoking vertex's at every corner, which the position-
       * dependent forms (positional, attenuated, spot, local viewer) break:
       * the light vector differs per vertex.  ABI 1.75 serves them with the
       * Cougar flat bit instead -- the engine lights every corner and the
       * bit spreads the provoking one, GL_FLAT exactly (docs/09-geometry-
       * engine.md section 9.10.7).  Without the bit they still refuse.
       */
      if (rast->flatshade &&
          (sem->positional || sem->attenuated || sem->spot ||
           light.local_viewer)) {
         if (!hw_flat_ok) {
            wildcat_hwtl_fallback(wvr, "flat shading with position-"
                                  "dependent lighting (the lit colour "
                                  "varies inside the primitive)");
            return false;
         }
         hw_flat = true;
      }
      if (sem->cur_normal >= 0 &&
          (unsigned)sem->cur_normal * 16u + 12u <= cb->size) {
         /* Not memcpy: sparc GCC emits the 12-byte copy out of line, and the
          * neighbouring normal_scale read already loads this buffer as
          * floats directly. */
         const float *s = (const float *)cb->ptr + sem->cur_normal * 4;

         cur_normal[0] = s[0];
         cur_normal[1] = s[1];
         cur_normal[2] = s[2];
      }
      if (sem->normal_scale >= 0 &&
          (unsigned)sem->normal_scale * 16u + 4u <= cb->size)
         normal_scale = ((const float *)cb->ptr)[sem->normal_scale * 4];
      lit_attr = sem->in_normal >= 0;
      lit_normal_mode = wvr->lit_normal_mode;
      pos_eye = wvr->lit_pos_eye;
      /*
       * ABI 1.52: GL_SEPARATE_SPECULAR_COLOR.  The fragment program adds
       * COLOR[1] after the environment; the engine does the same once the
       * four vendor words are sent (wc3dspec rung D), so a lit, single
       * 2D-unit, smooth, FILL draw arms them.  Anything else with that
       * program stays on the draw module, where COLOR[1] is real.
       */
      if (wvr->texenv_separate_specular) {
         if (!wvr->cs.separate_specular_supported || !textured ||
             units != 1 || rast->flatshade ||
             wvr->cs.texture.target != WC3C_TEX_TARGET_2D ||
             light.two_sided) {
            wildcat_hwtl_fallback(wvr, "separate specular outside its "
                                  "envelope (one 2D unit, smooth, "
                                  "single-sided)");
            return false;
         }
         light.separate_specular = 1;
      }
      /* The transform already carries GL_RESCALE_NORMAL's factor. */
      if (lit_normal_mode != WC_LIT_N_RAW)
         normal_scale = 1.0f;
   }
   if (!lit && wvr->texenv_separate_specular) {
      /* ABI 1.52: COLOR[1] here is glSecondaryColor, which no native path
       * carries -- the draw module does it. */
      wildcat_hwtl_fallback(wvr, "a secondary colour without lighting");
      return false;
   }
   /*
    * ABI 1.50: the texgen path.  The probe verified the recognized shape
    * against the interpreter and cached the verdict with the matrices; here
    * the per-draw state has to allow it -- these are exactly the states the
    * kernel refuses beside texgen, declined so the draw goes to the
    * interpreter instead of being dropped at begin.  A recognized shape in a
    * hostile state (or an unrecognized non-affine one) falls through to the
    * ordinary "not affine" refusal below.
    */
   /* ABI 1.77: a lit draw takes it only when its lighting was read in eye
    * space for it (lit_texgen_form, decided with texgen_state_ok above). */
   if ((!lit || lit_texgen_form) && texgen_state_ok) {
      const struct draw_buffer_info *cb =
         &draw->pt.user.constants[MESA_SHADER_VERTEX][0];

      texgen_codes = wvr->hwtl_fill->texgen_codes;
      /* The generated output is the engine's; take its slot out of the
       * affine machinery (the pack loop then writes the dummy STR words). */
      tex_slot[texgen_unit] = -1;
      lit_attr = sem->in_normal >= 0;
      if (sem->cur_normal >= 0 &&
          (unsigned)sem->cur_normal * 16u + 12u <= cb->size) {
         const float *s = (const float *)cb->ptr + sem->cur_normal * 4;

         cur_normal[0] = s[0];
         cur_normal[1] = s[1];
         cur_normal[2] = s[2];
      }
      /* normal_scale stays 1: GL_RESCALE_NORMAL is folded into the normal
       * matrix the engine gets, not into the vertex normals. */
      if (lit) {
         /* ABI 1.77 (wildcat_lit_texgen_mode). */
         light.texgen = 1;
         light.texgen_function = wildcat_lit_texgen_mode() == 2 ? 0x82u : 0u;
      }
   }

   /* Same rule as the draw-module path: no COLOR varying means the colour is
    * a fragment constant, and only a lone vec4 can be claimed as one.  This is
    * NOT cached -- the fragment constant changes independently of the vertex
    * shader's constants. */
   wildcat_vbuf_flat_color(wvr, col_slot >= 0 &&
                                wvr->two_unit_alpha_slot < 0);
   for (i = 0; i < 2; i++) {
      if (!textured || i >= units)
         tex_slot[i] = -1;
      if (tex_slot[i] < 0)
         continue;
      /*
       * The ST layout has no q, so a projective texture coordinate cannot be
       * expressed.  Every real vertex fetches w = 1, so the q output is
       * constant 1 exactly when it does not depend on x, y or z and its own
       * w column plus the constant term come to 1 -- which is what an ordinary
       * passthrough (a[3][3] = 1, bias = 0) gives.
       */
      if (!tex[i].present || tex[i].a[3][0] != 0.0f ||
          tex[i].a[3][1] != 0.0f || tex[i].a[3][2] != 0.0f ||
          (tex[i].two && (tex_a2[i][3][0] != 0.0f ||
                          tex_a2[i][3][1] != 0.0f ||
                          tex_a2[i][3][2] != 0.0f)) ||
          tex[i].a[3][3] + (tex[i].two ? tex_a2[i][3][3] : 0.0f) +
             tex[i].bias[3] != 1.0f) {
         /*
          * ABI 1.79: one unlit, unfogged 2D unit sends the projective
          * (s, t, r, q) and the rasterizer divides per fragment; the kernel
          * takes it on triangle lists beside nothing it has not measured.
          */
         if (tex[i].present && i == 0 &&
             wildcat_hwtl_projective_ok(wvr, units, lit, texgen_codes,
                                        clip_hw, poly_hw)) {
            wildcat_cs_set_projective(&wvr->cs, true);
            texcoords = wildcat_vbuf_texcoord_count(wvr);
            continue;
         }
         wildcat_hwtl_fallback(wvr, "the texture coordinate is projective or "
                               "not affine");
         return false;
      }
   }

   any_two = (tex_slot[0] >= 0 && tex[0].two) ||
             (tex_slot[1] >= 0 && tex[1].two);

   /* Resolve each attribute to a base pointer and a stride. */
   {
      const struct sp_velems_state *ve = sp->velems;
      const unsigned needed[7] = {
         pos.src,
         lit ? (sem->in_color >= 0 ? (unsigned)sem->in_color : pos.src) :
         col.present && col.linear ? col.src : pos.src,
         tex[0].present && tex[0].linear ? tex[0].src : pos.src,
         tex[1].present && tex[1].linear ? tex[1].src : pos.src,
         tex[0].present && tex[0].two ? tex[0].src2 : pos.src,
         tex[1].present && tex[1].two ? tex[1].src2 : pos.src,
         lit_attr ? (unsigned)sem->in_normal : pos.src };
      struct wc_hwtl_attr *dst[7] = { &pos_attr, &col_attr, &tex_attr[0],
                                      &tex_attr[1], &tex_attr2[0],
                                      &tex_attr2[1], &nrm_attr };
      /* The second texcoord input exists only for the texgen shape and the
       * normal only for a lit draw (one test per draw here; the ordinary
       * draw's loop is the four it always was). */
      const unsigned nattr = lit_attr ? 7u : any_two ? 6u : 4u;

      for (i = 0; i < nattr; i++) {
         const struct pipe_vertex_element *e;
         const struct pipe_vertex_buffer *vb;
         const uint8_t *base;

         if (i >= 4 && i < 6 && !(tex[i - 4].present && tex[i - 4].two)) {
            dst[i]->max_index = UINT_MAX;
            dst[i]->fetch = NULL;
            continue;
         }
         if (needed[i] >= ve->count) {
            wildcat_hwtl_fallback(wvr, "a shader input has no vertex element");
            return false;
         }
         e = &ve->velem[needed[i]];
         if (e->instance_divisor || e->vertex_buffer_index >=
                                    sp->num_vertex_buffers) {
            wildcat_hwtl_fallback(wvr, "instanced or unbound vertex element");
            return false;
         }
         vb = &sp->vertex_buffer[e->vertex_buffer_index];
         base = vb->is_user_buffer ? (const uint8_t *)vb->buffer.user :
                (vb->buffer.resource ?
                 (const uint8_t *)softpipe_resource_data(vb->buffer.resource) :
                 NULL);
         if (!base || !e->src_stride) {
            wildcat_hwtl_fallback(wvr, "an unmapped or zero-stride vertex "
                                  "buffer");
            return false;
         }
         dst[i]->base = base + vb->buffer_offset + e->src_offset;
         dst[i]->stride = e->src_stride;
         dst[i]->format = (enum pipe_format)e->src_format;
         dst[i]->max_index = UINT_MAX;
         /*
          * Decide the decoder now, before anything is emitted.  A format the
          * pack loop met undecoded used to drop the rest of the draw
          * (hwtl_bad_format); one Mesa cannot fetch as floats is now a
          * fallback, and every other one is decoded.
          */
         dst[i]->fetch = NULL;
         if (!wc_hwtl_format_listed(dst[i]->format)) {
            dst[i]->fetch = wc_hwtl_generic_fetch(dst[i]->format);
            if (!dst[i]->fetch) {
               wildcat_hwtl_fallback(wvr, "a vertex array format the packer "
                                     "cannot decode");
               return false;
            }
         }
         /*
          * Every element sits at base + index*stride, so if BOTH are 4-byte
          * aligned then every element is, and wc_hwtl_fetch() can use plain
          * float loads.  Proving it once here is what keeps the per-vertex
          * path free of memcpy on sparc64, where an unaligned load traps.
          */
         dst[i]->aligned =
            ((uintptr_t)dst[i]->base & 3u) == 0 && (e->src_stride & 3u) == 0;
         if (!vb->is_user_buffer) {
            unsigned esize = wc_hwtl_format_size(dst[i]->format);
            unsigned span = vb->buffer_offset + e->src_offset + esize;
            unsigned size = vb->buffer.resource->width0;

            if (!esize || span > size) {
               wildcat_hwtl_fallback(wvr, "a vertex element outside its "
                                     "buffer");
               return false;
            }
            dst[i]->max_index = (size - span) / e->src_stride;
         }
      }
      max_index = MIN2(MIN3(pos_attr.max_index, col_attr.max_index,
                            tex_attr[0].max_index),
                       tex_attr[1].max_index);
      if (any_two)
         max_index = MIN3(max_index, tex_attr2[0].max_index,
                          tex_attr2[1].max_index);
      if (lit_attr)
         max_index = MIN2(max_index, nrm_attr.max_index);
   }
   if (!wc_hwtl_position_components(pos_attr.format)) {
      wildcat_hwtl_fallback(wvr, "a position format the packer cannot "
                            "decode");
      return false;
   }
   /* ABI 1.79: a four-component texcoord array whose q reaches the output
    * (glTexCoord4) is projective too, though its map looks affine. */
   if (!wvr->cs.projective && textured && tex_slot[0] >= 0 &&
       tex[0].linear && tex[0].a[3][3] != 0.0f &&
       util_format_get_nr_components(tex_attr[0].format) == 4 &&
       wildcat_hwtl_projective_ok(wvr, units, lit, texgen_codes, clip_hw,
                                  poly_hw)) {
      wildcat_cs_set_projective(&wvr->cs, true);
      texcoords = wildcat_vbuf_texcoord_count(wvr);
   }
   /*
    * ABI 1.80: the engine's own linear texture-coordinate machinery.  The
    * reader already holds every texcoord output as an affine map of the
    * inputs, with GL_EYE_LINEAR's modelview and any texture matrix folded in,
    * so two shapes need nothing from GL's texgen state:
    *
    *  - S and T a function of the POSITION alone: GL_OBJECT_LINEAR codes on
    *    S and T with the map's rows as the planes (every position has w = 1,
    *    so the constant term joins the w column; the POT scale and bias fold
    *    in the same way) -- register 51's object-linear pair, 0xa2;
    *  - a function of the vertex TEXCOORD alone, not the identity: the live
    *    texture matrix, register 51 0xa1, the engine multiplying the (s, t)
    *    the packer sends raw.  The layout's r is 0 and its q 1, so the matrix
    *    carries the constant term in its q column, and a texcoord array that
    *    feeds r is only taken while the map ignores r.
    *
    * Both ride the texgen class (complex routine, normal-carrying layout with
    * the normal unread), one 2D unit, unlit, FILL, q constant 1 -- fogged
    * only on an ABI 1.81 kernel, multisampled only on 1.82, clipped only on
    * 1.83.  Anything mixed keeps the packer's map.
    */
   /* ABI 1.91: beside a second 2D unit, the unit whose map reads the
    * position (planes only -- a two-unit matrix stays on the packer). */
   if (!texgen_codes && !lit && textured && units == 2u &&
       wvr->cs.two_unit_texgen_supported && !wvr->fog_ok && !clip_hw &&
       !wvr->cs.msaa_active && tex_slot[0] >= 0 && tex_slot[1] >= 0 &&
       tex[1].present && tex[1].linear && tex[1].src == pos.src &&
       tex[0].src != pos.src)
      texgen_unit = 1;
   if (!texgen_codes && !lit && textured &&
       (units == 1 ||
        (units == 2u && wvr->cs.two_unit_texgen_supported &&
         !wvr->fog_ok && !clip_hw && !wvr->cs.msaa_active &&
         tex[texgen_unit].src == pos.src)) &&
       tex_slot[texgen_unit] >= 0 &&
       !wvr->cs.projective && wvr->cs.linear_texgen_supported &&
       wvr->cs.texture.target == WC3C_TEX_TARGET_2D &&
       /* ABI 1.81: fog beside unlit texgen */
       (!wvr->fog_ok || (wvr->cs.texgen_fog_supported && !lit)) &&
       /* ABI 1.82: multisampling beside unlit texgen */
       (!wvr->cs.msaa_active || (wvr->cs.texgen_msaa_supported && !lit)) &&
       /* ABI 1.83: user clip planes beside unlit texgen */
       (!clip_hw || (wvr->cs.texgen_clip_supported && !lit)) &&
       rast->fill_front == PIPE_POLYGON_MODE_FILL &&
       rast->fill_back == PIPE_POLYGON_MODE_FILL &&
       tex[texgen_unit].present && tex[texgen_unit].linear &&
       tex[texgen_unit].a[3][0] == 0.0f && tex[texgen_unit].a[3][1] == 0.0f &&
       tex[texgen_unit].a[3][2] == 0.0f) {
      const unsigned u = texgen_unit;
      const struct wc_hwtl_slot *t = &tex[u];
      const float (*a2)[4] = tex_a2 ? tex_a2[u] : NULL;
      const float s_scale = wvr->tex_s_scale[u], s_bias = wvr->tex_s_bias[u];
      const float t_scale = wvr->tex_t_scale[u], t_bias = wvr->tex_t_bias[u];

      if (t->src == pos.src && wildcat_texgen_linear_enabled() &&
          /* the second input (the texcoord's r and q) may only feed R and
           * Q, and q must come to 1 from a narrow texcoord's w */
          (!t->two ||
           (a2[0][0] == 0.0f && a2[0][1] == 0.0f && a2[0][2] == 0.0f &&
            a2[0][3] == 0.0f && a2[1][0] == 0.0f && a2[1][1] == 0.0f &&
            a2[1][2] == 0.0f && a2[1][3] == 0.0f &&
            a2[3][0] == 0.0f && a2[3][1] == 0.0f && a2[3][2] == 0.0f &&
            (a2[3][3] == 0.0f ||
             util_format_get_nr_components(tex_attr2[u].format) < 4))) &&
          t->a[3][3] + (t->two ? a2[3][3] : 0.0f) + t->bias[3] == 1.0f) {
         float planes[4][4];

         memset(planes, 0, sizeof(planes));
         for (i = 0; i < 4; i++) {
            planes[0][i] = t->a[0][i] * s_scale;
            planes[1][i] = t->a[1][i] * t_scale;
         }
         planes[0][3] += t->bias[0] * s_scale + s_bias;
         planes[1][3] += t->bias[1] * t_scale + t_bias;
         texgen_codes = WC3C_TEXGEN_OFF << 24 | WC3C_TEXGEN_OFF << 16 |
                        WC3C_TEXGEN_OBJECT << 8 | WC3C_TEXGEN_OBJECT;
         memcpy(linear_planes, planes, sizeof(linear_planes));
         linear_texgen = 1;
         /* Generated: the pack loop writes the dummy STR words. */
         tex_slot[u] = -1;
         wildcat_drops.hwtl_texgen_linear++;
      } else if (units == 1 && t->src != pos.src && !t->two &&
                 wildcat_tex_matrix_enabled() &&
                 !wc_hwtl_is_identity(t) &&
                 t->a[3][3] + t->bias[3] == 1.0f &&
                 /* the packer sends (s, t) raw: no POT rescale to fold */
                 s_scale == 1.0f && s_bias == 0.0f &&
                 t_scale == 1.0f && t_bias == 0.0f &&
                 util_format_get_nr_components(tex_attr[0].format) < 4 &&
                 (util_format_get_nr_components(tex_attr[0].format) < 3 ||
                  (t->a[0][2] == 0.0f && t->a[1][2] == 0.0f))) {
         static const struct wc_hwtl_slot identity = {
            .present = true, .linear = true,
            .a = { { 1, 0, 0, 0 }, { 0, 1, 0, 0 },
                   { 0, 0, 1, 0 }, { 0, 0, 0, 1 } },
         };
         const unsigned src = t->src;
         unsigned r;

         for (r = 0; r < 4; r++) {
            linear_matrix[r * 4 + 0] = t->a[r][0];
            linear_matrix[r * 4 + 1] = t->a[r][1];
            linear_matrix[r * 4 + 2] = t->a[r][2];
            linear_matrix[r * 4 + 3] = t->a[r][3] + t->bias[r];
         }
         linear_texgen = 2;
         /* The engine applies the map: the packer sends the raw (s, t). */
         tex[0] = identity;
         tex[0].src = src;
         wildcat_drops.hwtl_tex_matrix++;
      }
   }
   pos_is_2d = pos_attr.format == PIPE_FORMAT_R32G32_FLOAT;

   if (info->index_size) {
      idx = info->has_user_indices ? info->index.user :
            (info->index.resource ?
             softpipe_resource_data(info->index.resource) : NULL);
      if (!idx) {
         wildcat_hwtl_fallback(wvr, "an unmapped index buffer");
         return false;
      }
   }
   if (wc_hwtl_position_components(pos_attr.format) > 3 &&
       !wc_hwtl_position_w_is_one(&pos_attr, info, idx, draw_one,
                                  max_index)) {
      wildcat_hwtl_fallback(wvr, "a four-component position whose w is "
                            "not 1");
      return false;
   }

   /*
    * Flat shading, and why it is allowed on this path at all.
    *
    * The vbuf path implements GL_FLAT by duplicating the provoking vertex's
    * colour into every vertex of each primitive on the CPU, because Tomcat's
    * flat clip-output function only rewrites attributes when the primitive is
    * actually CLIPPED -- on the unclipped fast path the hardware interpolates
    * whichever clip function is selected.  This path never touches vertex
    * colours, which is the whole point of it, so it cannot do that duplication.
    *
    * But it does not have to.  Smooth interpolation across a triangle whose
    * three vertices carry the SAME colour yields that colour, which is exactly
    * what GL_FLAT would have produced -- so per-triangle uniformity is a
    * sufficient condition, and checking it needs no reasoning about provoking
    * vertices or about how a quad was split.  It also covers every mode this
    * path accepts, strips and fans included, for free.
    *
    * This is worth a pass over the colour array because the alternative is the
    * whole draw on the CPU: perf puts ~44% of this benchmark's cycles in
    * tgsi_exec_machine_run interpreting the vertex shader one instruction at a
    * time (fetch_src_file_channel alone is 14.4%), and immediate-mode GL sets
    * one glColor per primitive constantly, so the check usually passes.
    *
    * Raw bytes are compared rather than decoded colours: it is cheaper, and the
    * only way it can differ from a value comparison is by declaring two equal
    * colours unequal, which costs a fallback and never correctness.
    */
   if (rast->flatshade && !hw_flat &&
       ((lit && (lit_attr || sem->in_color >= 0)) ||
        (!lit && col_slot >= 0 && col.linear))) {
      /*
       * The same argument for a LIT draw.  The engine lights per vertex
       * and the rasterizer interpolates; GL_FLAT wants the provoking
       * vertex's colour across the primitive.  Those agree exactly when
       * every vertex of the primitive lights to the same value, which holds
       * when the NORMAL (and the colour, where GL_COLOR_MATERIAL tracks it)
       * is uniform inside the primitive -- per-FACE normals, which is what
       * faceted geometry has.  Position-dependent lighting is excluded
       * below, so the light vector is the same at every vertex too.
       *
       * This is the lit twin of the flat-shading win: refusing
       * every flat lit draw put ~12500 of planet's draws a run on the
       * software interpreter.
       */
      const unsigned esize = wc_hwtl_format_size(col_attr.format);
      /* The aligned flag guarantees every element sits on a 4-byte boundary,
       * so the equality test can run on whole words instead of a memcmp PLT
       * call per corner -- which perf put at 3% of matrix_square_rotating
       * (memcmp under wildcat_draw_vbo). */
      const bool words = col_attr.aligned && !(esize & 3u);
      /* Which arrays decide the primitive's colour: for a lit draw the
       * normal (always, when it is an array) and the colour only where it
       * is the tracked material; otherwise the colour alone. */
      const struct wc_hwtl_attr *check[2];
      unsigned ncheck = 0;
      bool uniform = true;
      unsigned t, a;

      /*
       * Measured: when the lit colour is position-free (or the draw is
       * unlit), the provoking vertex's normal and colour packed at all three
       * corners IS GL_FLAT, uniform or not -- so replicate instead of
       * scanning for uniformity and refusing.  planet's asteroids (per-vertex
       * normals, GL_FLAT, one directional light) were 16 refused draws a
       * frame on the software interpreter.  Position-dependent lighting
       * (positional, attenuated, spot, local viewer, the eye-space forms)
       * keeps the scan: replication would Gouraud the position terms.
       */
      /* A quad or polygon in LINE/POINT mode is drawn from its sub-triangles,
       * whose shared edges are not the primitive's outline; those keep the
       * uniformity scan and the fallback (piglit clipflat's line arms). */
      const bool fill_only = rast->fill_front == PIPE_POLYGON_MODE_FILL &&
                             rast->fill_back == PIPE_POLYGON_MODE_FILL;
      const bool split_prim = info->mode == MESA_PRIM_QUADS ||
                              info->mode == MESA_PRIM_QUAD_STRIP ||
                              info->mode == MESA_PRIM_POLYGON;
      if (!pos_eye && wildcat_vbuf_lighting_position_free(&wvr->cs) &&
          (fill_only || !split_prim)) {
         flat_replicate = true;
         ncheck = 0;
      } else if (lit && hw_flat_ok) {
         /* ABI 1.75: the eye-space forms -- the Cougar bit, no scan. */
         hw_flat = true;
         ncheck = 0;
      } else if (lit) {
         if (lit_attr)
            check[ncheck++] = &nrm_attr;
         if (sem->in_color >= 0 && wc_hwtl_format_size(col_attr.format))
            check[ncheck++] = &col_attr;
      } else if (esize) {
         check[ncheck++] = &col_attr;
      } else {
         uniform = false;
      }
      for (a = 0; uniform && a < ncheck; a++) {
         const struct wc_hwtl_attr *at = check[a];
         const unsigned asize = wc_hwtl_format_size(at->format);
         const bool aw = at->aligned && !(asize & 3u) &&
                         (at != &col_attr || words);

         if (!asize) {
            uniform = false;
            break;
         }
         for (t = 0; uniform && t < ntris; t++) {
            unsigned seq[3], k;
            const uint8_t *first;

            wc_hwtl_triangle(info->mode, t, seq);
            first = at->base + (size_t)MIN2(
               wc_hwtl_resolve(info, idx, draw_one->start,
                               draw_one->index_bias, seq[0]),
               max_index) * at->stride;
            for (k = 1; k < 3; k++) {
               const uint8_t *other = at->base + (size_t)MIN2(
                  wc_hwtl_resolve(info, idx, draw_one->start,
                                  draw_one->index_bias, seq[k]),
                  max_index) * at->stride;

               if (aw) {
                  const uint32_t *fw = (const uint32_t *)first;
                  const uint32_t *ow = (const uint32_t *)other;
                  unsigned w;

                  for (w = 0; w < (asize >> 2); w++)
                     if (fw[w] != ow[w]) {
                        uniform = false;
                        break;
                     }
                  if (!uniform)
                     break;
               } else if (memcmp(first, other, asize) != 0) {
                  uniform = false;
                  break;
               }
            }
         }
      }
      if (!uniform && !flat_replicate) {
         wildcat_hwtl_fallback(wvr, lit ?
                               "flat shading with a lit normal or tracked "
                               "colour that varies inside a primitive" :
                               "flat shading with a colour that varies "
                               "inside a primitive");
         return false;
      }
   }

   if (!wildcat_vbuf_target(wvr, &map))
      return true;		/* nothing to draw, and not a fallback */

   target_width = map.target_width;
   target_height = map.target_height;
   vp = &draw->viewports[0];
   flip_y = vp->scale[1] < 0.0f;
   wvr->last_flip_y = flip_y;

   /*
    * Fold the client viewport, the depth range and the framebuffer's placement
    * in the render target into the matrix.
    *
    * The hardware viewport packet keeps its proved full-surface form, so the
    * transform has to end in the same normalized device coordinates the
    * draw-module path computes by hand -- which is now normalized onto the
    * target with the framebuffer's y placement added (struct wildcat_vbuf_map):
    *
    *   x_ndc = 2 * (sx * x + tx) / map_width - 1
    *   y_ndc = 1 - 2 * (sy * y + ty) / map_height             client flips y
    *   y_ndc = 2 * (sy * y + ty + y_off) / map_height - 1     otherwise
    *   z_ndc = 2 * (sz * z + tz) - 1
    *
    * which is an affine map on NDC, hence a scale of the clip row plus a
    * multiple of the w row.  With the usual full-surface viewport on a
    * framebuffer that is the target it is exactly the identity, so this cannot
    * perturb the common case.
    */
   ascale[0] = 2.0f * vp->scale[0] / (float)map.map_width;
   aoffset[0] = 2.0f * vp->translate[0] / (float)map.map_width - 1.0f;
   if (flip_y) {
      ascale[1] = -2.0f * vp->scale[1] / (float)map.map_height;
      aoffset[1] = 1.0f - 2.0f * vp->translate[1] / (float)map.map_height;
   } else {
      ascale[1] = 2.0f * vp->scale[1] / (float)map.map_height;
      aoffset[1] = 2.0f * (vp->translate[1] + (float)map.y_off) /
                   (float)map.map_height - 1.0f;
   }
   ascale[2] = 2.0f * vp->scale[2];
   aoffset[2] = 2.0f * vp->translate[2] - 1.0f;

   /*
    * pos.a is the map from the raw attribute (x, y, z, w) to clip space, and a
    * 2- or 3-component float array always fetches w = 1, so column 3 folds into
    * the constant term.  The stream order is row-major for a column vector,
    * which is what pos.a already is.
    */
   for (i = 0; i < 3; i++) {
      for (j = 0; j < 3; j++)
         hw[i * 4 + j] = ascale[i] * pos.a[i][j] + aoffset[i] * pos.a[3][j];
      hw[i * 4 + 3] = ascale[i] * (pos.a[i][3] + pos.bias[i]) +
                      aoffset[i] * (pos.a[3][3] + pos.bias[3]);
   }
   for (j = 0; j < 3; j++)
      hw[12 + j] = pos.a[3][j];
   hw[15] = pos.a[3][3] + pos.bias[3];
   if (pos_eye) {
      /*
       * The packer hands the engine MV x P, so the engine's transform
       * is hw x MV^-1 -- the same clip-space result, from an eye-space
       * vertex.  A 2D attribute has no probed z column to carry through
       * the product, so it stays on the CPU.
       */
      float t[16];

      if (pos_is_2d) {
         wildcat_hwtl_fallback(wvr, "eye-space positional lighting with a "
                               "2D position attribute");
         return false;
      }
      for (i = 0; i < 4; i++)
         for (j = 0; j < 4; j++)
            t[i * 4 + j] = hw[i * 4 + 0] * wvr->lit_mvi[0 * 4 + j] +
                           hw[i * 4 + 1] * wvr->lit_mvi[1 * 4 + j] +
                           hw[i * 4 + 2] * wvr->lit_mvi[2 * 4 + j] +
                           (j == 3 ? hw[i * 4 + 3] : 0.0f);
      memcpy(hw, t, sizeof(hw));
   }
   if (pos_is_2d) {
      /* z is fetched as 0, so its column can never contribute. */
      for (i = 0; i < 4; i++)
         hw[i * 4 + 2] = 0.0f;
   }

   /*
    * Culling.  The hardware's device space is bottom-origin, which is GL's
    * window space, while rast->front_ccw is expressed in Gallium's framebuffer
    * space -- st flips it for a Y_0_BOTTOM target, which is the same condition
    * that makes the viewport y scale positive.  Undoing that recovers
    * glFrontFace, which is what the hardware wants.
    */
   cull_on = rast->cull_face != PIPE_FACE_NONE;
   if (rast->cull_face == PIPE_FACE_FRONT_AND_BACK)
      return true;		/* GL draws nothing at all */
   cull_front = rast->cull_face == PIPE_FACE_FRONT;
   front_ccw = flip_y ? rast->front_ccw : !rast->front_ccw;

   /*
    * ABI 1.42: the user clip planes, in the space routine 0x24 sees them in.
    * st/mesa hands over _ClipUserPlane, i.e. planes in CLIP space.  The vendor
    * loads its EYE-space planes and sends no modelview for a pure clip state,
    * which left the routine's input space open; the Blade settled it on
    * Measured (probe glwcclip): the routine dots the planes with the RAW
    * VERTEX and ignores the modelview register -- identity modelview plus
    * object-space planes cut at the exact eye-space column, while the real
    * modelview plus eye-space planes cut where those numbers read as an
    * object-space plane.  So the planes go out in OBJECT space regardless of
    * fog: p_obj = MVP^T p_clip, with the recovered `pos.a` as the map from
    * the raw attribute to clip space and its bias (a clip-space translation)
    * folded into w.
    */
   if (clip_hw) {
      float planes[6][4] = { { 0 } };
      /* softpipe forwards set_clip_state to the draw module without keeping
       * a copy; the planes live behind its six frustum planes. */
      const float (*ucp)[4] = (const float (*)[4])&draw->plane[6];
      unsigned p;

      for (p = 0; p < 6; p++) {
         if (!(rast->clip_plane_enable & (1u << p)))
            continue;
         for (j = 0; j < 4; j++) {
            float v = 0.0f;

            for (i = 0; i < 4; i++)
               v += pos.a[i][j] * ucp[p][i];
            planes[p][j] = v;
         }
         for (i = 0; i < 4; i++)
            planes[p][3] += pos.bias[i] * ucp[p][i];
      }
      wildcat_cs_set_clip(&wvr->cs, rast->clip_plane_enable, planes);
   } else {
      wildcat_cs_set_clip(&wvr->cs, 0, NULL);
   }

   /*
    * Before the fragment state, which reads modelview_valid to decide whether
    * it may arm fog (ABI 1.32).  ABI 1.74: a lit draw whose packer hands
    * the engine eye-space positions sends the identity -- the engine's fog
    * distance is (modelview x vertex).z and that vertex is already eye-space.
    */
   wildcat_cs_set_modelview(&wvr->cs, wvr->fog_ok ?
                            (lit && pos_eye ? wc_fog_identity_mv :
                             wvr->fog_modelview) : NULL);
   if (!wildcat_vbuf_msaa_control(wvr))
      return true;
   if (!wildcat_vbuf_fragment_state(wvr, &fragment))
      return true;
   if (!wildcat_vbuf_scissor(wvr, &fragment, &map, flip_y, vp))
      return true;
   fragment.flat_shade = hw_flat;
   wildcat_cs_set_polygon_offset(&wvr->cs, rast->offset_tri,
                                 rast->offset_scale, rast->offset_units);
   wildcat_cs_set_polygon_stipple(
      &wvr->cs, wvr->poly_stipple_hw && rast->poly_stipple_enable,
      wvr->poly_stipple);
   wildcat_cs_set_polygon_smooth(&wvr->cs, rast->poly_smooth);
   if (poly_hw) {
      /*
       * ABI 1.43.  The edges / vertices a LINE / POINT face produces rasterize
       * with the Cougar line / point registers, so the triangle stream carries
       * the raster state a lines / points draw would.  The draw module's
       * stipple stage is not running here, so the Cougar stipple takes the
       * GL pattern directly (Gallium stores factor - 1).
       */
      struct wc3c_primitive_raster_state primitive;

      memset(&primitive, 0, sizeof(primitive));
      primitive.primitive = WC3C_PRIMITIVE_TRIANGLES;
      primitive.point_size = rast->point_size;
      primitive.line_width = rast->line_width;
      primitive.flatshade = 0;
      primitive.point_smooth = rast->point_smooth;
      primitive.smooth_point_face = rast->point_smooth &&
         (rast->fill_front == PIPE_POLYGON_MODE_POINT ||
          rast->fill_back == PIPE_POLYGON_MODE_POINT);
      primitive.line_smooth = rast->line_smooth;
      primitive.line_stipple = rast->line_stipple_enable;
      if (primitive.line_stipple) {
         primitive.line_stipple_factor = rast->line_stipple_factor + 1u;
         primitive.line_stipple_pattern = rast->line_stipple_pattern;
      } else {
         primitive.line_stipple_factor = 1u;
         primitive.line_stipple_pattern = 0xffffu;
      }
      wildcat_cs_set_primitive_raster(&wvr->cs, &primitive);
   } else if (hw_flat) {
      /* ABI 1.75: the flat clip-output rows (0x92/0x93/0x97) carry the
       * provoking colour onto the vertices a clip makes; the Cougar bit
       * does the rest (docs/09-geometry-engine.md section 9.10.7). */
      struct wc3c_primitive_raster_state primitive = wvr->cs.primitive_raster;

      primitive.primitive = WC3C_PRIMITIVE_TRIANGLES;
      primitive.flatshade = 1;
      primitive.smooth_point_face = 0;
      wildcat_cs_set_primitive_raster(&wvr->cs, &primitive);
   } else {
      wildcat_cs_set_primitive_raster(&wvr->cs, NULL);
   }
   wildcat_cs_set_transform(&wvr->cs, hw);
   wildcat_cs_set_cull(&wvr->cs, cull_on, cull_front, front_ccw);
   wildcat_cs_set_lighting(&wvr->cs, lit ? &light : NULL);
   /* ABI 1.50: the verified matrices live in the cache entry this draw hit
    * or filled. */
   {
      /* Lighting beside texgen in its first form hands the engine eye-space
       * normals (the lighting reader's XFORM mode), so the texgen normal
       * matrix is the identity there. */
      static const float id3[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };

      if (linear_texgen)
         wildcat_cs_set_texgen_linear(&wvr->cs, texgen_codes,
                                      linear_texgen == 1 ? linear_planes :
                                      NULL,
                                      linear_texgen == 2 ? linear_matrix :
                                      NULL);
      else
         wildcat_cs_set_texgen(&wvr->cs, texgen_codes,
                               lit && light.texgen &&
                               lit_normal_mode != WC_LIT_N_RAW ? id3 :
                               wvr->hwtl_fill->texgen_it,
                               wvr->hwtl_fill->texgen_mv);
      /* ABI 1.91: the generating unit (after the setters reset it). */
      if (texgen_codes || linear_texgen)
         wildcat_cs_set_texgen_unit(&wvr->cs, texgen_unit);
   }
   /* ABI 1.51: the native n-gon class for this draw (0 for everything
    * else, so no stale class survives into a later triangle draw). */
   wildcat_cs_set_ngon(&wvr->cs, !ngon_hw ? 0u :
                       info->mode == MESA_PRIM_QUADS ? WC3C_CMD_PRIM_QUADS :
                       info->mode == MESA_PRIM_QUAD_STRIP ?
                       WC3C_CMD_PRIM_QUAD_STRIP : WC3C_CMD_PRIM_POLYGON);
   if (poly_hw) {
      /*
       * Gallium's fill_front/fill_back are named by the same front_ccw the
       * cull state was derived from, so once that is in hardware device space
       * the hardware's front IS Gallium's front: no swap.  The mode numbering
       * (FILL 0, LINE 1, POINT 2) is mapped explicitly all the same.
       */
      static const uint32_t mode_map[3] = {
         WC3C_POLYGON_FILL, WC3C_POLYGON_LINE, WC3C_POLYGON_POINT
      };

      wildcat_cs_set_polygon_mode(&wvr->cs,
                                  mode_map[rast->fill_front & 3u],
                                  mode_map[rast->fill_back & 3u]);
   }

   if (wildcat_cs_begin(&wvr->cs, target_width, target_height, &fragment)) {
      /* A state combination the stream layer refuses (nothing emitted) is
       * a fallback, not a lost draw: every caller of this path decides its
       * state through the same checks, so a refusal here is a combination
       * the checks above did not foresee. */
      if (wvr->cs.begin_refused) {
         wildcat_hwtl_fallback(wvr, "the stream layer refused this state "
                               "combination");
         return false;
      }
      return true;
   }

   /* The constant-colour cases can be resolved once for the whole draw. */
   if (lit) {
      /*
       * The vertex colour is the material (or nothing) under lighting: the
       * colour input when the program has one, else the current colour.
       */
      const struct draw_buffer_info *cb =
         &draw->pt.user.constants[MESA_SHADER_VERTEX][0];

      col_is_constant = sem->in_color < 0;
      if (col_is_constant && sem->cur_color >= 0 &&
          (unsigned)sem->cur_color * 16u + 16u <= cb->size) {
         const float *s = (const float *)cb->ptr + sem->cur_color * 4;

         flat[0] = s[0];
         flat[1] = s[1];
         flat[2] = s[2];
         flat[3] = s[3];
      }
      col_is_passthrough = !col_is_constant;
   } else {
      const float *cc = col_slot < 0 ? wvr->flat_color :
                        (col.linear ? NULL : col.bias);

      if (cc) {
         flat[0] = cc[0];
         flat[1] = cc[1];
         flat[2] = cc[2];
         flat[3] = cc[3];
         if (rast->clamp_vertex_color)
            for (i = 0; i < 4; i++)
               flat[i] = SATURATE(flat[i]);
      }
      col_is_constant = cc != NULL;
      col_is_passthrough = !col_is_constant && wc_hwtl_is_identity(&col);
   }
   /*
    * Clamping cannot move a value that is already in [0,1], and a UNORM8 array
    * read straight through is: every arm of wc_hwtl_fetch that decodes one
    * produces p[i]/255 or the literal 1.0f.  So the SATURATE loop below runs
    * only when the source can leave the range -- a float array, or any
    * transform that is not the identity.
    *
    * It is worth deciding here rather than per vertex: the clamp compiles to
    * four FP compare-and-branch pairs a vertex, and the annotation of
    * `bench -c 0` put one `fbule,pn` at 8.9% of wildcat_hwtl_draw.
    */
   col_needs_clamp = rast->clamp_vertex_color && !col_is_constant && !lit &&
      !(col_is_passthrough && wc_hwtl_format_is_unorm8(col_attr.format)) &&
      (wildcat_color_clamp_mode() == 1 ||
       (wildcat_color_clamp_mode() == 2 &&
        (wvr->cs.msaa_active || poly_hw || ngon_hw || texgen_codes ||
         linear_texgen)));
   for (i = 0; i < 2; i++) {
      tex_is_passthrough[i] = tex_slot[i] < 0 ||
         (tex[i].linear && !tex[i].two && wc_hwtl_is_identity(&tex[i]));
      /* See the pack loop: passthrough two-float texcoords with identity POT
       * scale/bias skip the per-vertex q test and scale/bias math.  The
       * two-float format is what pins q == 1 (wc_hwtl_fetch fills it). */
      /* Two 2D units carry four words (two pairs), and each
       * pair is passthrough on its own -- Quake II's whole world. */
      tex_fast2f[i] = tex_slot[i] >= 0 && tex_is_passthrough[i] &&
         texcoords == 2u * units &&
         tex_attr[i].format == PIPE_FORMAT_R32G32_FLOAT &&
         wvr->tex_s_scale[i] == 1.0f && wvr->tex_s_bias[i] == 0.0f &&
         wvr->tex_t_scale[i] == 1.0f && wvr->tex_t_bias[i] == 0.0f;
   }
   /* The fast packer's shape (see wc_pack_fast_triangles): proved once. */
   /* GL_FLAT replication rides along unlit (wc_pack_fast_triangles_flat):
    * there is no normal to replicate. */
   /* ABI 1.75: the Cougar flat bit needs the corners rotated (the general
    * loop below); the fast loops keep their order. */
   pack_fast = wildcat_pack_fast_enabled() && !lit && !texgen_codes &&
      !linear_texgen &&
      !pos_eye && !wvr->bitmap_alpha_carrier &&
      !ngon_hw && !hw_flat &&
      /* A vec4 position reaches here only with every w 1; the fast loops
       * read x, y, z and skip it. */
      (pos_attr.format == PIPE_FORMAT_R32G32B32_FLOAT ||
       pos_attr.format == PIPE_FORMAT_R32G32B32A32_FLOAT || pos_is_2d) &&
      pos_attr.aligned &&
      /* A float colour carries its clamp into the fast loop (col_mode 4
       * and 6); the unorm8 ones never need it. */
      (col_is_constant ||
       (col_is_passthrough &&
        (col_attr.format == PIPE_FORMAT_R8G8B8A8_UNORM ||
         col_attr.format == PIPE_FORMAT_B8G8R8A8_UNORM ||
         ((col_attr.format == PIPE_FORMAT_R32G32B32A32_FLOAT ||
           col_attr.format == PIPE_FORMAT_R32G32B32_FLOAT) &&
          col_attr.aligned)))) &&
      ((!textured && texcoords == 0) ||
       (textured && units == 1 && tex_fast2f[0] && tex_attr[0].aligned &&
        texcoords == 2) ||
       (textured && units == 2 && tex_fast2f[0] && tex_fast2f[1] &&
        tex_attr[0].aligned && tex_attr[1].aligned && texcoords == 4));
   if (pack_fast) {
      pf->tex_base = textured ? tex_attr[0].base : NULL;
      pf->tex_stride = textured ? tex_attr[0].stride : 0;
      pf->tex2_base = textured && units == 2 ? tex_attr[1].base : NULL;
      pf->tex2_stride = textured && units == 2 ? tex_attr[1].stride : 0;
      pf->col_base = col_is_constant ? NULL : col_attr.base;
      pf->col_stride = col_is_constant ? 0 : col_attr.stride;
      pf->col_mode = col_is_constant ? 0u :
         col_attr.format == PIPE_FORMAT_R8G8B8A8_UNORM ? 1u :
         col_attr.format == PIPE_FORMAT_B8G8R8A8_UNORM ? 2u :
         col_attr.format == PIPE_FORMAT_R32G32B32A32_FLOAT ?
            (col_needs_clamp ? 4u : 3u) :
            (col_needs_clamp ? 6u : 5u);
      pf->pos_base = pos_attr.base;
      pf->pos_stride = pos_attr.stride;
      pf->pos_2d = pos_is_2d;
      pf->idx = idx;
      pf->index_size = info->index_size;
      pf->start = draw_one->start;
      /* wc_hwtl_resolve applies the bias to INDEXED draws only. */
      pf->bias = info->index_size ? draw_one->index_bias : 0;
      pf->max_index = max_index;
      pf->flat[0] = flat[0]; pf->flat[1] = flat[1];
      pf->flat[2] = flat[2]; pf->flat[3] = flat[3];
      pf->flat_shade = flat_replicate && !col_is_constant;
      pf->flat_first = rast->flatshade_first;
      /*
       * A filled quad list or quad strip under its own begin header: four
       * vertices a quad instead of six, two a strip step instead of six.
       * The fast packer's shape is inside the kernel's n-gon family
       * (unlit, no texgen) once these hold too: no user-clip or multisample
       * routine, at most one 2D unit.  A flat quad strip keeps the lists:
       * its quads share the vertices a replication would rewrite.  Pixels
       * are byte-identical to the lists (docs/09-geometry-engine.md
       * section 9.9.6).
       */
      if (wildcat_native_quads_enabled() && wvr->cs.ngon_supported &&
          /* ABI 1.88: beside user clip planes, routine 0x24 */
          (!clip_hw || wvr->cs.clip_ngon_supported) &&
          /* ABI 1.87: beside multisampling, the msaa routine */
          (!wvr->cs.msaa_active || wvr->cs.msaa_ngon_supported) &&
          !poly_hw && !hw_flat &&
          /* ABI 1.90: two units on the per-attribute stream, without
           * clipping or multisampling */
          (units <= 1u ||
           (units == 2u && wvr->cs.two_unit_ngon_supported && !clip_hw &&
            !wvr->cs.msaa_active)) &&
          (!textured || wvr->cs.texture.target == WC3C_TEX_TARGET_2D) &&
          draw_one->count >= 4u) {
         if (info->mode == MESA_PRIM_QUADS)
            nat_class = WC3C_CMD_PRIM_QUADS;
         else if (info->mode == MESA_PRIM_QUAD_STRIP && !pf->flat_shade)
            nat_class = WC3C_CMD_PRIM_QUAD_STRIP;
      }
   }
   if (wvr->bitmap_mask && wildcat_trace_enabled())
      mesa_logw("wildcat: bitmap HWTL colour %.3f %.3f %.3f %.3f, "
                "RGBA=%u alpha-test=%u func=%u ref=%u\n",
                flat[0], flat[1], flat[2], flat[3],
                wvr->cs.rgba_vertices, fragment.alpha_test,
                fragment.alpha_func, fragment.alpha_ref);

   /*
    * ABI 1.51: a native n-gon is ONE primitive packet with the vertices in
    * draw order -- no triangle decomposition, no chunking (a split would
    * need the vendor's edge flags; the size cap was enforced upfront).  The
    * accepted class is untextured and smooth, so a vertex is just the
    * colour and the position.
    */
   if (ngon_hw) {
      unsigned nv = draw_one->count;
      int64_t pack_t0;
      unsigned c;

      if (!wildcat_cs_room_for(&wvr->cs, nv)) {
         if (wildcat_cs_submit(&wvr->cs))
            return true;
         wildcat_vbuf_mark_native_outputs(wvr);
         if (wildcat_cs_begin(&wvr->cs, target_width, target_height,
                              &fragment))
            return true;
      }
      rgba = wvr->cs.rgba_vertices;
      stride = wildcat_vbuf_hw_stride(wvr, rgba);
      {
         uint32_t *packed = wildcat_cs_triangle_payload(&wvr->cs, nv);

         if (!packed)
            return true;
         pack_t0 = os_time_get_nano();
         for (c = 0; c < nv; c++) {
            uint32_t *o = &packed[c * stride];
            unsigned vi = MIN2(wc_hwtl_resolve(info, idx, draw_one->start,
                                               draw_one->index_bias, c),
                               max_index);
            float in[4], v[4];

            if (col_is_constant) {
               v[0] = flat[0]; v[1] = flat[1];
               v[2] = flat[2]; v[3] = flat[3];
            } else {
               if (!wc_hwtl_fetch(&col_attr, vi, in))
                  goto unsupported_format;
               if (col_is_passthrough) {
                  v[0] = in[0]; v[1] = in[1];
                  v[2] = in[2]; v[3] = in[3];
               } else {
                  wc_hwtl_apply(&col, in, v);
               }
               if (col_needs_clamp)
                  for (i = 0; i < 4; i++) {
                     float cv = v[i];

                     cv = cv < 0.0f ? 0.0f : cv;
                     cv = cv > 1.0f ? 1.0f : cv;
                     v[i] = cv;
                  }
            }
            wildcat_pack_float(&o[0], v[0]);
            wildcat_pack_float(&o[1], v[1]);
            wildcat_pack_float(&o[2], v[2]);
            if (rgba)
               wildcat_pack_float(&o[3], v[3]);
            if (!wc_hwtl_fetch(&pos_attr, vi, in))
               goto unsupported_format;
            wildcat_pack_float(&o[stride - 3], in[0]);
            wildcat_pack_float(&o[stride - 2], in[1]);
            wildcat_pack_float(&o[stride - 1], pos_is_2d ? 0.0f : in[2]);
         }
         wildcat_drops.pack_ns += os_time_get_nano() - pack_t0;
      }
      if (wildcat_cs_commit_triangle_payload(&wvr->cs, nv)) {
         wildcat_drops.hwtl_commit_failed++;
         return true;
      }
      wildcat_drops.draws_submitted++;
      wildcat_drops.hwtl_triangles += ntris;
      if (wvr->cs.batching)
         wildcat_vbuf_mark_native_outputs(wvr);
      else if (!wildcat_cs_submit(&wvr->cs))
         wildcat_vbuf_mark_native_outputs(wvr);
      wildcat_drops.hwtl_draws++;
      return true;
   }

   /*
    * The filled native quads: the vertices in draw order, in packets of at
    * most 508 (quads) or 510 (a strip, restarting on its last two so every
    * quad is drawn once).  The quad counts are the validator's (docs
    * section 8.9.3); a trailing partial quad is dropped, as GL drops it.
    */
   if (nat_class) {
      const bool quads = nat_class == WC3C_CMD_PRIM_QUADS;
      const unsigned maxv = quads ? 508u : 510u;
      const unsigned overlap = quads ? 0u : 2u;
      const unsigned total = draw_one->count -
                             draw_one->count % (quads ? 4u : 2u);
      unsigned first = 0, sent = 0;

      while (first + 4u <= total) {
         const unsigned nv = MIN2(total - first, maxv);
         int64_t pack_t0;
         uint32_t *packed;

         if (!wildcat_cs_room_for(&wvr->cs, nv)) {
            if (wildcat_cs_submit(&wvr->cs))
               return true;
            wildcat_vbuf_mark_native_outputs(wvr);
            if (wildcat_cs_begin(&wvr->cs, target_width, target_height,
                                 &fragment))
               return true;
            continue;
         }
         rgba = wvr->cs.rgba_vertices;
         stride = wildcat_vbuf_hw_stride(wvr, rgba);
         packed = wildcat_cs_triangle_payload(&wvr->cs, nv);
         if (!packed)
            return true;
         pack_t0 = os_time_get_nano();
         pf->stride = stride;
         pf->rgba = rgba;
         wc_pack_fast_run(pf, packed, first, nv);
         wildcat_drops.pack_ns += os_time_get_nano() - pack_t0;
         wildcat_cs_set_prim_class(&wvr->cs, nat_class);
         if (wildcat_cs_commit_triangle_payload(&wvr->cs, nv)) {
            wildcat_cs_set_prim_class(&wvr->cs, 0);
            wildcat_drops.hwtl_commit_failed++;
            return true;
         }
         wildcat_cs_set_prim_class(&wvr->cs, 0);
         wildcat_drops.draws_submitted++;
         sent += nv;
         first += nv - overlap;
      }
      wildcat_drops.hwtl_triangles += ntris;
      wildcat_drops.pack_fast_triangles += ntris;
      wildcat_drops.native_quad_draws++;
      wildcat_drops.native_quad_verts_saved += 3ull * ntris - sent;
      if (wvr->cs.batching)
         wildcat_vbuf_mark_native_outputs(wvr);
      else if (!wildcat_cs_submit(&wvr->cs))
         wildcat_vbuf_mark_native_outputs(wvr);
      wildcat_drops.hwtl_draws++;
      return true;
   }

   /*
    * ABI 1.84: a LIT filled quad list or quad strip in draw order under its
    * own begin header -- the triangles' lit routine, four vertices a quad
    * instead of six; ABI 1.85: a texgen one, on the complex routine.  The loop below packs "units" of consecutive vertices
    * instead of triangles: four for a quad, two for a strip step, in packets
    * of at most 508 / 510 vertices (a strip's next packet restarts on the
    * last two).  Smooth shading only: the flat helpers work per triangle, and
    * which corner the engine takes for a flat quad is not measured.
    */
   if (!pack_fast &&
       (lit || texgen_codes || linear_texgen ||
        /* ABI 1.86: an unlit 3D/cube textured quad */
        (textured && wvr->cs.texture.target != WC3C_TEX_TARGET_2D) ||
        /* ABI 1.90: two units (the per-attribute stream) */
        units == 2u) &&
       (units != 2u ||
        (wvr->cs.two_unit_ngon_supported && !clip_hw &&
         !wvr->cs.msaa_active)) &&
       (!lit || wvr->cs.lit_ngon_supported) &&
       /* ABI 1.85: texgen (shape-read or linear) quads */
       ((!texgen_codes && !linear_texgen) ||
        wvr->cs.texgen_ngon_supported) &&
       wildcat_native_quads_enabled() && wvr->cs.ngon_supported &&
       (!clip_hw || wvr->cs.clip_ngon_supported) &&
       (!wvr->cs.msaa_active || wvr->cs.msaa_ngon_supported) &&
       !poly_hw && !hw_flat &&
       !flat_replicate && !rast->flatshade &&
       units <= 2u &&
       (!textured || wvr->cs.texture.target == WC3C_TEX_TARGET_2D ||
        wvr->cs.target_ngon_supported) &&
       draw_one->count >= 4u &&
       (info->mode == MESA_PRIM_QUADS || info->mode == MESA_PRIM_QUAD_STRIP)) {
      gen_class = info->mode == MESA_PRIM_QUADS ? WC3C_CMD_PRIM_QUADS :
                                                  WC3C_CMD_PRIM_QUAD_STRIP;
      gen_unit = gen_class == WC3C_CMD_PRIM_QUADS ? 4u : 2u;
      gen_total = draw_one->count - draw_one->count % gen_unit;
   }

   while (gen_class ? gen_first + 4u <= gen_total : emitted < ntris) {
      unsigned chunk = MIN2(ntris - emitted, WC3C_MAX_PRIM_TRI_VERTICES / 3u);
      /* The vertices this packet carries, and its units (triangles, or the
       * quad class's vertex runs). */
      unsigned nverts = chunk * 3u, nunits = chunk, upv = 3u;
      int64_t pack_t0;
      unsigned t, c, n = 0;

      if (gen_class) {
         nverts = MIN2(gen_total - gen_first,
                       gen_class == WC3C_CMD_PRIM_QUADS ? 508u : 510u);
         upv = gen_unit;
         nunits = nverts / upv;
      }
      if (!wildcat_cs_room_for(&wvr->cs, nverts)) {
         if (wildcat_cs_submit(&wvr->cs))
            return true;
         wildcat_vbuf_mark_native_outputs(wvr);
         if (wildcat_cs_begin(&wvr->cs, target_width, target_height,
                              &fragment))
            return true;
         continue;
      }

      /* Both are re-derived from the same fragment state every begin, but read
       * them back rather than assume they survived the re-emit. */
      rgba = wvr->cs.rgba_vertices;
      stride = wildcat_vbuf_hw_stride(wvr, rgba);
      texcoords = wildcat_vbuf_texcoord_count(wvr);
      uint32_t *packed =
         wildcat_cs_triangle_payload(&wvr->cs, nverts);

      if (!packed)
         return true;

      pack_t0 = os_time_get_nano();
      if (pack_fast) {
         pf->stride = stride;
         pf->rgba = rgba;
         wc_pack_fast_dispatch(pf, info->mode, packed, emitted, chunk);
         wildcat_drops.pack_fast_triangles += chunk;
      } else
      for (t = 0; t < nunits; t++) {
         unsigned seq[4], vi_prov = 0;

         if (gen_class) {
            for (c = 0; c < upv; c++)
               seq[c] = gen_first + t * upv + c;
         } else
            wc_hwtl_triangle(info->mode, emitted + t, seq);
         if (hw_flat)
            wc_hwtl_flat_triangle(info->mode, emitted + t,
                                  rast->flatshade_first,
                                  wildcat_hw_flat_corner(), seq);
         if (flat_replicate)
            vi_prov = MIN2(wc_hwtl_resolve(info, idx, draw_one->start,
                                           draw_one->index_bias,
                                           wc_hwtl_provoking(info->mode,
                                                             emitted + t,
                                                             rast->flatshade_first)),
                           max_index);
         for (c = 0; c < upv; c++, n++) {
            uint32_t *o = &packed[n * stride];
            unsigned vi = MIN2(wc_hwtl_resolve(info, idx, draw_one->start,
                                               draw_one->index_bias, seq[c]),
                               max_index);
            /* GL_FLAT by replication: colour and normal from the provoking
             * vertex, position and texcoords from this one. */
            const unsigned va = flat_replicate ? vi_prov : vi;
            float in[4], v[4];
            unsigned base = 0;

            if (textured) {
               /* One (s,t) pair per hardware unit, in unit order: [s0,t0] for
                * one unit, [s0,t0,s1,t1] for two, and a lone 3D/cube unit's
                * third component instead.  Two units are 2D-only, so the r
                * arm and unit 1's pair never coexist. */
               for (unsigned u = 0; u < units; u++) {
                  uint32_t *ot = &o[u * 2u];
                  const float *src_v;
                  float rq;

                  if (tex_slot[u] < 0) {
                     /* A constant FS texcoord has no VS output.  The
                      * texture sync folded it into the POT scale/bias. */
                     wildcat_pack_float(&ot[0],
                        wvr->coord_index[u] == UINT_MAX ?
                           wvr->tex_s_bias[u] : 0.0f);
                     wildcat_pack_float(&ot[1],
                        wvr->coord_index[u] == UINT_MAX ?
                           wvr->tex_t_bias[u] : 0.0f);
                     if (texcoords == 3)
                        wildcat_pack_float(&ot[2], 0.0f);
                     continue;
                  }
                  /* ABI 1.48: a 2D unit on the complex lit layout carries a
                   * dummy r word; write it before the fast paths continue. */
                  if (texcoords == 3 &&
                      wvr->cs.texture.target == WC3C_TEX_TARGET_2D)
                     wildcat_pack_float(&ot[2], 0.0f);
                  if (!wc_hwtl_fetch(&tex_attr[u], vi, in))
                     goto unsupported_format;
                  if (tex_fast2f[u]) {
                     /* A passthrough (s,t) pair from a two-float array with
                      * identity POT scale/bias: fetch guarantees q == 1 and
                      * r == 0, so the rq test and the two scale/bias
                      * multiply-adds below are per-vertex no-ops.  Quake III's
                      * whole texcoord stream is this shape. */
                     wildcat_pack_float(&ot[0], in[0]);
                     wildcat_pack_float(&ot[1], in[1]);
                     continue;
                  }
                  if (tex_is_passthrough[u]) {
                     src_v = in;
                  } else {
                     wc_hwtl_apply(&tex[u], in, v);
#ifndef WILDCAT_HWTL_NO_TWO
                     if (any_two && tex[u].two) {
                        float in2[4];

                        if (!wc_hwtl_fetch(&tex_attr2[u], vi, in2))
                           goto unsupported_format;
                        wc_hwtl_apply_add2(tex_a2[u], in2, v);
                     }
#endif
                     src_v = v;
                  }
                  if (texcoords == 4 && units == 1) {
                     /* ABI 1.79: the projective (s, t, r, q); the POT bias
                      * applies to s/q, so it is multiplied by q here. */
                     const float q = src_v[3];

                     if (q != 1.0f)
                        wildcat_drops.proj_texcoord_fragment++;
                     wildcat_pack_float(&ot[0], src_v[0] *
                                                wvr->tex_s_scale[u] +
                                                wvr->tex_s_bias[u] * q);
                     wildcat_pack_float(&ot[1], src_v[1] *
                                                wvr->tex_t_scale[u] +
                                                wvr->tex_t_bias[u] * q);
                     wildcat_pack_float(&ot[2], src_v[2]);
                     wildcat_pack_float(&ot[3], q);
                     continue;
                  }
                  /* s/q before the POT scale; see wildcat_vbuf_rcp_q().
                   * wc_hwtl_fetch() sets component 3 to 1 for every narrow
                   * format and wc_hwtl_apply() is a full 4x4, so this is the
                   * correctly transformed q whichever branch above ran. */
                  rq = wildcat_vbuf_rcp_q(src_v[3]);
                  wildcat_pack_float(&ot[0], src_v[0] * rq *
                                             wvr->tex_s_scale[u] +
                                             wvr->tex_s_bias[u]);
                  wildcat_pack_float(&ot[1], src_v[1] * rq *
                                             wvr->tex_t_scale[u] +
                                             wvr->tex_t_bias[u]);
                  if (texcoords == 3 &&
                      wvr->cs.texture.target != WC3C_TEX_TARGET_2D)
                     wildcat_pack_float(&ot[2], src_v[2] * rq *
                                                wvr->tex_r_scale[u] +
                                                wvr->tex_r_bias[u]);
               }
               base = texcoords;
            } else if (texcoords) {
               /* ABI 1.48: the untextured complex lit layout carries three
                * dummy STR words ahead of the colour. */
               wildcat_pack_float(&o[0], 0.0f);
               wildcat_pack_float(&o[1], 0.0f);
               wildcat_pack_float(&o[2], 0.0f);
               base = texcoords;
            }

            /* Not memcpy: SPARC GCC emits a 16-byte copy out of line, so
             * either of these cost a call into libc per vertex -- 6.3% of this
             * function in the `bench -c 0` profile.  Four assignments of a
             * float[4] the compiler can see are aligned cost four loads and
             * four stores. */
            if (col_is_constant) {
               v[0] = flat[0]; v[1] = flat[1];
               v[2] = flat[2]; v[3] = flat[3];
            } else {
               if (!wc_hwtl_fetch(&col_attr, va, in))
                  goto unsupported_format;
               if (col_is_passthrough) {
                  v[0] = in[0]; v[1] = in[1];
                  v[2] = in[2]; v[3] = in[3];
               } else {
                  wc_hwtl_apply(&col, in, v);
               }
               /* The draw module clamps colour outputs under this flag, so
                * the hardware path has to produce the same values -- except
                * where the values provably cannot leave [0,1]; see
                * col_needs_clamp.
                *
                * Written as two single-sided ternaries per channel so sparc
                * GCC emits fcmps+fmovs (conditional moves) instead of the
                * fcmp+branch SATURATE compiled to: perf put 14.5% of this
                * function on that one `fbule` (glwcscene) -- an
                * fcc-to-branch bubble four times per vertex, paid by every
                * float-colour app (Quake III's unorm8 colours skip the clamp
                * entirely). */
               if (col_needs_clamp)
                  for (i = 0; i < 4; i++) {
                     float cv = v[i];

                     cv = cv < 0.0f ? 0.0f : cv;
                     cv = cv > 1.0f ? 1.0f : cv;
                     v[i] = cv;
                  }
            }
            wildcat_pack_float(&o[base + 0], v[0]);
            wildcat_pack_float(&o[base + 1], v[1]);
            wildcat_pack_float(&o[base + 2], v[2]);
            if (rgba)
               wildcat_pack_float(&o[base + 3],
                                  wvr->bitmap_alpha_carrier ? 1.0f : v[3]);
            if (lit || texgen_codes || linear_texgen) {
               /* ABI 1.44: the normal, between the colour and the position,
                * scaled as Mesa's object-space path scales it.  ABI 1.50: a
                * texgen draw carries the RAW normal (normal_scale stays 1;
                * GL_RESCALE_NORMAL is folded into the engine's normal
                * matrix instead). */
               const float *nv = cur_normal;
               uint32_t *on = &o[base + (rgba ? 4u : 3u)];

               if (lit_attr) {
                  if (!wc_hwtl_fetch(&nrm_attr, va, in))
                     goto unsupported_format;
                  nv = in;
               }
               if (lit_normal_mode == WC_LIT_N_RAW) {
                  wildcat_pack_float(&on[0], nv[0] * normal_scale);
                  wildcat_pack_float(&on[1], nv[1] * normal_scale);
                  wildcat_pack_float(&on[2], nv[2] * normal_scale);
               } else {
                  /*
                   * The shader's own lighting normal, computed here so
                   * the engine dots a normal that is already right --
                   * GL_NORMALIZE's unit normal, or an anisotropic
                   * modelview's eye-space inverse-transpose.  Both are
                   * exact in float; the engine's rsqrt is not.
                   */
                  float nx = nv[0], ny = nv[1], nz = nv[2];

                  if (lit_normal_mode >= WC_LIT_N_XFORM) {
                     const float *m = wvr->lit_nm;
                     float ex = m[0] * nx + m[1] * ny + m[2] * nz;
                     float ey = m[3] * nx + m[4] * ny + m[5] * nz;
                     float ez = m[6] * nx + m[7] * ny + m[8] * nz;

                     nx = ex; ny = ey; nz = ez;
                  }
                  if (lit_normal_mode == WC_LIT_N_UNIT ||
                      lit_normal_mode == WC_LIT_N_XFORM_UNIT) {
                     float d = nx * nx + ny * ny + nz * nz;

                     if (d > 0.0f) {
                        float r = 1.0f / sqrtf(d);

                        nx *= r; ny *= r; nz *= r;
                     }
                  }
                  wildcat_pack_float(&on[0], nx);
                  wildcat_pack_float(&on[1], ny);
                  wildcat_pack_float(&on[2], nz);
               }
            }

            if (!wc_hwtl_fetch(&pos_attr, vi, in))
               goto unsupported_format;
            if (pos_eye) {
               /* The eye-space position, MV x (x, y, z, 1). */
               const float *m = wvr->lit_mv;
               float x = in[0], y = in[1], z = in[2];

               wildcat_pack_float(&o[stride - 3],
                                  m[0] * x + m[1] * y + m[2] * z + m[3]);
               wildcat_pack_float(&o[stride - 2],
                                  m[4] * x + m[5] * y + m[6] * z + m[7]);
               wildcat_pack_float(&o[stride - 1],
                                  m[8] * x + m[9] * y + m[10] * z + m[11]);
            } else {
               wildcat_pack_float(&o[stride - 3], in[0]);
               wildcat_pack_float(&o[stride - 2], in[1]);
               wildcat_pack_float(&o[stride - 1],
                                  pos_is_2d ? 0.0f : in[2]);
            }
         }
      }
      wildcat_drops.pack_ns += os_time_get_nano() - pack_t0;

      if (gen_class) {
         unsigned quads = gen_class == WC3C_CMD_PRIM_QUADS ? nverts / 4u :
                                                            nverts / 2u - 1u;

         wildcat_cs_set_prim_class(&wvr->cs, gen_class);
         if (wildcat_cs_commit_triangle_payload(&wvr->cs, nverts)) {
            wildcat_cs_set_prim_class(&wvr->cs, 0);
            wildcat_drops.hwtl_commit_failed++;
            return true;
         }
         wildcat_cs_set_prim_class(&wvr->cs, 0);
         wildcat_drops.draws_submitted++;
         wildcat_drops.hwtl_triangles += 2u * quads;
         wildcat_drops.native_quad_verts_saved += 6ull * quads - nverts;
         gen_first += gen_class == WC3C_CMD_PRIM_QUADS ? nverts : nverts - 2u;
         continue;
      }
      if (wildcat_cs_commit_triangle_payload(&wvr->cs, chunk * 3u)) {
         wildcat_drops.hwtl_commit_failed++;
         return true;
      }
      wildcat_drops.draws_submitted++;
      wildcat_drops.hwtl_triangles += chunk;
      emitted += chunk;
   }
   if (gen_class)
      wildcat_drops.native_quad_draws++;

   /*
    * Cross-call batching: leave the stream open so the next GL draw appends
    * its own state block and primitives to this submission.  wildcat_cs cuts
    * the batch when a budget is reached and flushes it at every boundary that
    * has to observe the result, so nothing above this layer can see the delay.
    *
    * The outputs are marked here rather than after a successful submit, which
    * is what the unbatched path does: the framebuffer, blend and depth state
    * this reads belong to THIS draw, and by the time the batch is submitted
    * they may already describe a later one.  The cost is that a submission
    * that ultimately fails leaves the ownership flags claiming pixels that
    * were never written -- a failed DRAW is counted, and it means the frame
    * is wrong in any case.
    */
   if (wvr->cs.batching)
      wildcat_vbuf_mark_native_outputs(wvr);
   else if (!wildcat_cs_submit(&wvr->cs))
      wildcat_vbuf_mark_native_outputs(wvr);
   wildcat_drops.hwtl_draws++;
   return true;

unsupported_format:
   /*
    * The current reserved payload did not advance the stream.  Earlier chunks
    * of this draw may already be committed, so submit that valid prefix and
    * report the whole draw as dropped rather than leave state pending.
    */
   if (!wildcat_cs_submit(&wvr->cs))
      wildcat_vbuf_mark_native_outputs(wvr);
   wildcat_drops.hwtl_bad_format++;
   if (!wvr->warned_hwtl_format) {
      wvr->warned_hwtl_format = true;
      mesa_logw("wildcat: a vertex array format this path does not decode "
                "(position %u, colour %u, texcoord %u); the rest of the draw "
                "is dropped (further ones are counted, not logged)\n",
                (unsigned)pos_attr.format, (unsigned)col_attr.format,
                (unsigned)tex_attr[0].format);
   }
   return true;
}

static bool
wildcat_vbuf_draw_samples_depth(const struct softpipe_context *sp)
{
   unsigned sampler_mask;
   unsigned count;

   if (!sp->fs_variant)
      return false;

   sampler_mask = sp->fs_variant->info.samplers_declared;
   count = MIN2(sp->num_sampler_views[MESA_SHADER_FRAGMENT],
                PIPE_MAX_SAMPLERS);
   for (unsigned unit = 0; unit < count; unit++) {
      const struct pipe_sampler_view *view;

      if (!(sampler_mask & (1u << unit)))
         continue;
      view = sp->sampler_views[MESA_SHADER_FRAGMENT][unit];
      if (view && util_format_is_depth_or_stencil(view->format))
         return true;
   }

   return false;
}

/* The pending deferral for `res`, or NULL. */
static struct wildcat_shadow_clear *
wildcat_shadow_clear_find(struct wildcat_vbuf_render *wvr,
                          const struct pipe_resource *res)
{
   if (!res)
      return NULL;
   for (unsigned i = 0; i < WILDCAT_SHADOW_CLEAR_SLOTS; i++)
      if (wvr->shadow_color[i].res == res)
         return &wvr->shadow_color[i];
   return NULL;
}

/* A slot holding no deferral, or NULL if every one is busy. */
static struct wildcat_shadow_clear *
wildcat_shadow_clear_free_slot(struct wildcat_vbuf_render *wvr)
{
   for (unsigned i = 0; i < WILDCAT_SHADOW_CLEAR_SLOTS; i++)
      if (!wvr->shadow_color[i].res)
         return &wvr->shadow_color[i];
   return NULL;
}

/* Forget a deferral without running it: the caller knows the shadow is about to
 * be overwritten with something better (hardware content), or that softpipe has
 * just cleared the resource itself. */
static void
wildcat_shadow_clear_forget(struct wildcat_vbuf_render *wvr,
                            struct pipe_resource *res)
{
   struct wildcat_shadow_clear *e = wildcat_shadow_clear_find(wvr, res);

   if (e)
      pipe_resource_reference(&e->res, NULL);
}

/*
 * Run a deferral against a resource that is NOT the bound framebuffer.
 *
 * fallback_clear() always targets the current framebuffer, so it cannot be used
 * here; fill the resource's own storage through a write map instead.  Only a
 * clear whose write mask covers every channel is ever deferred (see
 * wildcat_clear), so an unmasked fill is exact.
 */
static void
wildcat_shadow_clear_fill_offscreen(struct pipe_context *pipe,
                                    struct wildcat_vbuf_render *wvr,
                                    struct wildcat_shadow_clear *e)
{
   struct pipe_resource *res = e->res;
   struct pipe_transfer *transfer = NULL;
   struct pipe_box box = {
      .x = 0, .y = 0, .z = 0,
      .width = res->width0,
      .height = res->height0,
      .depth = 1,
   };
   union util_color uc;
   void *ptr;

   ptr = wvr->fallback_texture_map(pipe, res, 0, PIPE_MAP_WRITE, &box,
                                   &transfer);
   if (ptr) {
      util_pack_color(e->value.f, res->format, &uc);
      util_fill_rect(ptr, res->format, transfer->stride, 0, 0,
                     box.width, box.height, &uc);
      pipe->texture_unmap(pipe, transfer);
   }
   pipe_resource_reference(&e->res, NULL);
}

/*
 * Run a colour clear that was deferred because the hardware was going to own
 * the buffer.  Call this before ANY path that reads softpipe's colour shadow.
 *
 * `res` names the resource whose deferral to run; NULL means the bound colour
 * attachment.  A deferral for the bound attachment goes through
 * fallback_clear(), which is what softpipe's own tile cache expects; any other
 * resource is filled through a map, because fallback_clear() cannot address it.
 *
 * Deliberately ownership-neutral, unlike the depth version: a plain map for
 * reading must not transfer ownership to software, and the one caller that
 * really is taking ownership (the softpipe divert) already marks it after the
 * render.  Dropping the entry first keeps this idempotent.
 */
static void
wildcat_vbuf_materialize_shadow_color_res(struct pipe_context *pipe,
                                          struct wildcat_vbuf_render *wvr,
                                          struct pipe_resource *res)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   struct pipe_resource *bound =
      fb->nr_cbufs ? fb->cbufs[0].texture : NULL;
   struct wildcat_shadow_clear *e;

   if (!res)
      res = bound;
   e = wildcat_shadow_clear_find(wvr, res);
   if (!e)
      return;

   if (res == bound) {
      union pipe_color_union value = e->value;
      uint32_t mask = e->mask;

      pipe_resource_reference(&e->res, NULL);
      wvr->fallback_clear(pipe, PIPE_CLEAR_COLOR0, mask, 0, NULL, &value,
                          0.0, 0);
   } else {
      wildcat_shadow_clear_fill_offscreen(pipe, wvr, e);
   }
}

static void
wildcat_vbuf_materialize_shadow_color(struct pipe_context *pipe,
                                      struct wildcat_vbuf_render *wvr)
{
   wildcat_vbuf_materialize_shadow_color_res(pipe, wvr, NULL);
}

/*
 * Record a deferral for `res`, evicting the least-recently-taken slot by
 * running it if every slot is busy.  Refreshing the same resource replaces its
 * value, which is what a second glClear of the same buffer means.
 */
static void
wildcat_shadow_clear_defer(struct pipe_context *pipe,
                           struct wildcat_vbuf_render *wvr,
                           struct pipe_resource *res,
                           const union pipe_color_union *value, uint32_t mask)
{
   struct wildcat_shadow_clear *e = wildcat_shadow_clear_find(wvr, res);

   if (!e)
      e = wildcat_shadow_clear_free_slot(wvr);
   if (!e) {
      /* Every slot is busy, which needs more distinct colour resources with an
       * unread deferred clear than any client here produces.  Run slot 0's so
       * its content is not silently lost, and take it. */
      e = &wvr->shadow_color[0];
      wildcat_vbuf_materialize_shadow_color_res(pipe, wvr, e->res);
   }
   pipe_resource_reference(&e->res, res);
   e->value = *value;
   e->mask = mask;
}

static void
wildcat_vbuf_materialize_shadow_depth(struct pipe_context *pipe,
                                      struct wildcat_vbuf_render *wvr)
{
   const union pipe_color_union unused_color = {0};
   struct pipe_resource *resource =
      wvr->softpipe->framebuffer.zsbuf.texture;

   if (!wvr->shadow_depth_clear_pending)
      return;

   /* Depth only: a hardware stencil clear never defers its shadow fill, so
    * there is nothing here to materialise for stencil. */
   wvr->fallback_clear(pipe, PIPE_CLEAR_DEPTH, 0, 0, NULL, &unused_color,
                       wvr->shadow_depth_clear_value, 0);
   wvr->shadow_depth_clear_pending = false;
   wildcat_vbuf_mark_software_depth(wvr, resource);
}

static void
wildcat_vbuf_invalidate_mismatched_scanout(
   struct wildcat_vbuf_render *wvr,
   const struct pipe_framebuffer_state *fb);

static void
wildcat_vbuf_recheck_scanout_before_render(struct wildcat_vbuf_render *wvr)
{
   if (wvr->cs.x11_client && (!wvr->x11_policy_valid ||
                             wvr->x11_policy_frame != wvr->frame_serial)) {
      wildcat_cs_x11_update(&wvr->cs);
      wvr->x11_policy_valid = true;
      wvr->x11_policy_frame = wvr->frame_serial;
      if (wildcat_vbuf_fb_is_windowed_display(wvr, &wvr->softpipe->framebuffer))
         (void)wildcat_cs_set_hidden_draw(&wvr->cs, true);
   }
   if (!wvr->scanout_recheck_before_render)
      return;
   wvr->scanout_recheck_before_render = false;
   wildcat_vbuf_invalidate_mismatched_scanout(
      wvr, &wvr->softpipe->framebuffer);
}

static void
wildcat_vbuf_sync_native_zs(struct pipe_context *pipe,
                            struct wildcat_vbuf_render *wvr)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   struct pipe_resource *resource = fb->zsbuf.texture;
   struct pipe_transfer *transfer = NULL;
   struct pipe_box box;
   void *ptr;

   if (!resource || (wvr->native_depth != resource &&
                     wvr->native_stencil != resource))
      return;
   /* Cached tiles predate the native writes we are about to read back.  Flush
    * any genuinely software-dirty content and invalidate every cache entry so
    * the next softpipe access reloads the refreshed transfer backing. */
   if (wvr->softpipe->zsbuf_cache)
      sp_flush_tile_cache(wvr->softpipe->zsbuf_cache);
   box.x = 0;
   box.y = 0;
   box.z = fb->zsbuf.first_layer;
   box.width = fb->width;
   box.height = fb->height;
   box.depth = 1;
   ptr = pipe->texture_map(pipe, resource, fb->zsbuf.level,
                           PIPE_MAP_READ, &box, &transfer);
   if (ptr)
      pipe->texture_unmap(pipe, transfer);
}

/*
 * THE OWNERSHIP LATCH, AND HOW A DIVERT HANDS ITS RESULT BACK.
 *
 * A diverted draw reads the hardware's colour and depth into softpipe, draws
 * there, and leaves softpipe's copies authoritative (software_color /
 * software_depth).  Every later draw on that framebuffer then has to follow it
 * onto the CPU, and nothing but a native colour clear ever ends that: Quake III
 * and Team Arena each sat at a fraction of a frame per second behind a single
 * unrecognised program.  So after a divert the software result is pushed
 * back and the hardware becomes the authority again:
 *   - depth through DRM_IOCTL_WILDCAT_ZS_WRITE (ABI 1.69), the exact inverse of
 *     wildcat_depth_readback_fill: the same row mapping, the same raw word;
 *   - colour through the texture path -- the vendor's colour DrawPixels wedges
 *     this board (docs/10-fragment-pipeline.md section 10.5.4) -- as one
 *     native GL_REPLACE quad sampling an upload of it.
 *
 * Only the draw's own screen rectangle moves, both ways.  A pre-pass runs the
 * draw through this backend's vertex path with emission off and keeps the
 * window-space bounds (wildcat_vbuf_draw_bounds); the divert reads back only
 * that rectangle and pushes back only that rectangle.  That is sound for a
 * plane the hardware owned before the divert -- outside the rectangle the
 * hardware already holds the right pixels -- and ONLY for such a plane: one
 * softpipe already owned goes back whole.  A push that fails leaves the
 * plane with softpipe, which then has to be completed from the hardware
 * outside the rectangle before it can be trusted (wildcat_vbuf_fill_outside).
 *
 * WILDCAT_PUSHBACK=0 is the old latch outright, WILDCAT_PUSHBACK_BOUNDS=0
 * keeps the push but moves the whole framebuffer, both for A/B.
 */
static bool
wildcat_pushback_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_PUSHBACK", true);
   return cached != 0;
}

static bool
wildcat_pushback_bounds_enabled(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = debug_get_bool_option("WILDCAT_PUSHBACK_BOUNDS", true);
   return cached != 0;
}

/*
 * WILDCAT_PUSHBACK_FAIL=1 (colour), 2 (depth) or 3 (both) makes that push
 * report failure without trying: the test hook for the completion path
 * (wildcat_vbuf_fill_outside), which no working system otherwise reaches.
 */
static unsigned
wildcat_pushback_fail_mask(void)
{
   static int cached = -1;

   if (cached < 0)
      cached = (int)debug_get_num_option("WILDCAT_PUSHBACK_FAIL", 0) & 3;
   return (unsigned)cached;
}

/* Can this framebuffer's planes be handed back at all? */
static bool
wildcat_vbuf_pushback_eligible(struct wildcat_vbuf_render *wvr)
{
   struct wildcat_vbuf_map map;

   /* Only a framebuffer the hardware target represents 1:1; an unbound FBO
    * simply stays in softpipe, as it always has, and is not a failure. */
   return wildcat_pushback_enabled() &&
          wildcat_vbuf_map_compute(wvr, &map) == WC_MAP_OK && map.sub_rect &&
          !wvr->cs.msaa_active &&
          !wildcat_vbuf_framebuffer_multisampled(wvr);
}

static void
wildcat_vbuf_full_box(const struct pipe_framebuffer_state *fb,
                      struct pipe_box *box)
{
   box->x = 0;
   box->y = 0;
   box->z = 0;
   box->width = fb->width;
   box->height = fb->height;
   box->depth = 1;
}

/*
 * The draw's window-space bounding rectangle, in resource coordinates (the
 * draw module's window y IS the resource row, whichever way the viewport
 * faces).  Runs the ordinary draw-module path into this backend with
 * `bounds_only` set, so clipping, culling and wide primitives are all as the
 * real draw will have them; softpipe_draw_vbo flushes the draw module before
 * it returns, so every primitive has been counted by then.  Returns false when
 * the pre-pass cannot run; an empty rectangle means the draw touches nothing.
 */
static bool
wildcat_vbuf_draw_bounds(struct pipe_context *pipe,
                         struct wildcat_vbuf_render *wvr,
                         const struct pipe_draw_info *info,
                         unsigned drawid_offset,
                         const struct pipe_draw_indirect_info *indirect,
                         const struct pipe_draw_start_count_bias *draws,
                         unsigned num_draws, struct pipe_box *box)
{
   struct softpipe_context *sp = wvr->softpipe;
   const struct pipe_framebuffer_state *fb = &sp->framebuffer;
   const struct pipe_rasterizer_state *rast = sp->rasterizer;
   float margin;
   int x0, y0, x1, y1;

   if (indirect || !wildcat_pushback_bounds_enabled())
      return false;
   /* Anything a previous native draw left in the draw module goes out now,
    * not into the bounds. */
   draw_flush(sp->draw);
   wvr->bounds_only = true;
   wvr->bounds_hit = false;
   wvr->bounds_min[0] = wvr->bounds_min[1] = FLT_MAX;
   wvr->bounds_max[0] = wvr->bounds_max[1] = -FLT_MAX;
   wildcat_sp_restore_deferred(wvr);
   wvr->fallback_draw_vbo(pipe, info, drawid_offset, indirect, draws,
                          num_draws);
   draw_flush(sp->draw);
   wvr->bounds_only = false;

   if (!wvr->bounds_hit || !(wvr->bounds_min[0] <= wvr->bounds_max[0]) ||
       !(wvr->bounds_min[1] <= wvr->bounds_max[1])) {
      box->x = box->y = box->z = 0;
      box->width = box->height = 0;
      box->depth = 1;
      return true;
   }
   /* Rasterisation rules and point/line extents, conservatively. */
   margin = 1.0f;
   if (rast)
      margin += MAX2(rast->point_size, rast->line_width) * 0.5f + 1.0f;
   x0 = (int)floorf(MAX2(wvr->bounds_min[0] - margin, 0.0f));
   y0 = (int)floorf(MAX2(wvr->bounds_min[1] - margin, 0.0f));
   x1 = (int)ceilf(MIN2(wvr->bounds_max[0] + margin, (float)fb->width));
   y1 = (int)ceilf(MIN2(wvr->bounds_max[1] + margin, (float)fb->height));
   box->x = x0;
   box->y = y0;
   box->z = 0;
   box->width = MAX2(x1 - x0, 0);
   box->height = MAX2(y1 - y0, 0);
   box->depth = 1;
   return true;
}

/*
 * Top-origin target row of the first row of a resource-coordinate rectangle,
 * and the resource row that target row k of it comes from: the readback's own
 * mapping (wildcat_depth_readback_fill, wildcat_readback_fill).
 */
static unsigned
wildcat_vbuf_box_target_top(const struct wildcat_vbuf_render *wvr,
                            const struct pipe_box *box)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;

   return wvr->last_flip_y ? (unsigned)box->y :
      fb->height - (unsigned)box->y - (unsigned)box->height;
}

static unsigned
wildcat_vbuf_box_row(const struct wildcat_vbuf_render *wvr,
                     const struct pipe_box *box, unsigned k)
{
   return wvr->last_flip_y ? k : (unsigned)box->height - 1u - k;
}

/* Depth half: softpipe's depth words for `box` into the hardware plane. */
static bool
wildcat_vbuf_push_depth(struct pipe_context *pipe,
                        struct wildcat_vbuf_render *wvr,
                        const struct pipe_box *region)
{
   struct softpipe_context *sp = wvr->softpipe;
   const struct pipe_framebuffer_state *fb = &sp->framebuffer;
   struct pipe_resource *resource = fb->zsbuf.texture;
   const struct util_format_description *desc;
   struct pipe_transfer *transfer = NULL;
   struct pipe_box box = *region;
   const uint8_t *ptr;
   uint32_t *words;
   unsigned w = box.width, h = box.height;
   int ret;

   desc = resource ? util_format_description(resource->format) : NULL;
   if (!desc || !util_format_has_depth(desc) || !wvr->cs.zs_write_supported ||
       fb->zsbuf.level || fb->zsbuf.first_layer || fb->zsbuf.last_layer ||
       fb->zsbuf.format != resource->format)
      return false;
   if (!w || !h)
      return true;
   words = malloc((size_t)w * h * sizeof(*words));
   if (!words)
      return false;
   if (sp->zsbuf_cache)
      sp_flush_tile_cache(sp->zsbuf_cache);
   box.z = fb->zsbuf.first_layer;
   /* softpipe's own map: wildcat_texture_map would fill it from the
    * hardware, which is the very copy this replaces. */
   ptr = wvr->fallback_texture_map(pipe, resource, 0, PIPE_MAP_READ, &box,
                                   &transfer);
   if (!ptr) {
      free(words);
      return false;
   }
   /* The plane keeps the top 24 bits. */
   for (unsigned k = 0; k < h; k++) {
      uint32_t *dst = words + (size_t)k * w;

      util_format_unpack_z_32unorm(
         resource->format, dst,
         ptr + (size_t)wildcat_vbuf_box_row(wvr, &box, k) * transfer->stride,
         w);
      for (unsigned x = 0; x < w; x++)
         dst[x] &= 0xffffff00u;
   }
   pipe->texture_unmap(pipe, transfer);
   ret = wildcat_cs_zs_write(&wvr->cs, (uint32_t)box.x,
                             wildcat_vbuf_box_target_top(wvr, &box), w, h,
                             words, w * 4u);
   free(words);
   return !ret;
}

/* One row of `format` into RGBA8 bytes; the window-buffer layouts inline. */
static void
wildcat_vbuf_row_to_rgba8(enum pipe_format format, uint8_t *dst,
                          const uint8_t *src, unsigned w)
{
   if (format == PIPE_FORMAT_B8G8R8X8_UNORM ||
       format == PIPE_FORMAT_B8G8R8A8_UNORM) {
      const bool opaque = format == PIPE_FORMAT_B8G8R8X8_UNORM;

      for (unsigned x = 0; x < w; x++) {
         dst[x * 4u + 0] = src[x * 4u + 2];
         dst[x * 4u + 1] = src[x * 4u + 1];
         dst[x * 4u + 2] = src[x * 4u + 0];
         dst[x * 4u + 3] = opaque ? 255u : src[x * 4u + 3];
      }
   } else {
      util_format_unpack_rgba_8unorm_rect(format, dst, w * 4u, src, 0, w,
                                          1u);
   }
}

/* Colour half: one native GL_REPLACE quad over `box`, sampling an upload of
 * softpipe's colour there, drawn straight through the command stream with
 * every fragment operation off. */
static bool
wildcat_vbuf_push_color(struct pipe_context *pipe,
                        struct wildcat_vbuf_render *wvr,
                        struct pipe_resource *color,
                        const struct pipe_box *region)
{
   struct softpipe_context *sp = wvr->softpipe;
   const struct pipe_framebuffer_state *fb = &sp->framebuffer;
   const struct pipe_surface *cbuf = &fb->cbufs[0];
   const struct util_format_unpack_description *unpack;
   struct wc3c_fragment_state fragment;
   struct pipe_transfer *transfer = NULL;
   struct wildcat_vbuf_map map;
   struct pipe_box box = *region;
   const uint8_t *src;
   uint8_t *texels = NULL;
   uint32_t addresses[6] = {0}, address = 0;
   unsigned w = box.width, h = box.height, pot_w, pot_h, rows, top;
   bool have_alpha, allocated = false, ok = false;

   if (!fb->nr_cbufs || cbuf->texture != color || cbuf->level ||
       cbuf->first_layer || cbuf->last_layer ||
       cbuf->format != color->format || !wvr->cs.texture_supported)
      return false;
   unpack = util_format_unpack_description(color->format);
   if (!unpack || (!unpack->unpack_rgba_8unorm &&
                   !unpack->unpack_rgba_8unorm_rect))
      return false;
   if (wildcat_vbuf_map_compute(wvr, &map) != WC_MAP_OK || !map.sub_rect ||
       fb->width > map.fb_width || fb->height > map.fb_height)
      return false;
   if (!w || !h)
      return true;
   pot_w = util_next_power_of_two(w);
   pot_h = util_next_power_of_two(h);
   if (pot_w > 2048u || pot_h > 2048u)
      return false;
   /* ABI 1.67 row bands: send only the rows the quad samples. */
   rows = wvr->cs.tex_rows_supported ? h : pot_h;
   texels = calloc((size_t)pot_w * rows, 4u);
   if (!texels)
      return false;

   if (sp->cbuf_cache[0])
      sp_flush_tile_cache(sp->cbuf_cache[0]);
   box.z = cbuf->first_layer;
   src = wvr->fallback_texture_map(pipe, color, 0, PIPE_MAP_READ, &box,
                                   &transfer);
   if (!src)
      goto out;
   /* Texture row k is target row top + k, so t = 0 is the quad's top edge. */
   for (unsigned k = 0; k < h; k++)
      wildcat_vbuf_row_to_rgba8(
         color->format, texels + (size_t)k * pot_w * 4u,
         src + (size_t)wildcat_vbuf_box_row(wvr, &box, k) * transfer->stride,
         w);
   pipe->texture_unmap(pipe, transfer);
   transfer = NULL;

   if (wildcat_cs_tex_alloc(&wvr->cs, WC3C_TEX_TARGET_2D, pot_w, pot_h, 1u,
                            0u, DRM_WILDCAT_TEX_FORMAT_RGBA8, &address))
      goto out;
   allocated = true;
   if (wvr->cs.tex_rows_supported ?
       wildcat_cs_tex_upload_rows(&wvr->cs, address, pot_w, pot_h, 0u, h,
                                  DRM_WILDCAT_TEX_FORMAT_RGBA8, texels) :
       wildcat_cs_tex_upload(&wvr->cs, WC3C_TEX_TARGET_2D, address, pot_w,
                             pot_h, 1u, DRM_WILDCAT_TEX_FORMAT_RGBA8, texels))
      goto out;

   /* Every piece of sticky stream state a draw inherits, set for a plain
    * window-space quad -- the draw-module path's own resets, plus clip. */
   addresses[0] = address;
   wildcat_cs_set_primitive_raster(&wvr->cs, NULL);
   wildcat_cs_set_polygon_offset(&wvr->cs, false, 0.0f, 0.0f);
   wildcat_cs_set_polygon_stipple(&wvr->cs, false, wvr->poly_stipple);
   wildcat_cs_set_polygon_smooth(&wvr->cs, false);
   wildcat_cs_set_transform(&wvr->cs, NULL);
   wildcat_cs_set_modelview(&wvr->cs, NULL);
   wildcat_cs_set_lighting(&wvr->cs, NULL);
   wildcat_cs_set_texgen(&wvr->cs, 0, NULL, NULL);
   wildcat_cs_set_ngon(&wvr->cs, 0);
   wildcat_cs_set_projective(&wvr->cs, false);
   wildcat_cs_set_clip(&wvr->cs, 0, NULL);
   wildcat_cs_set_cull(&wvr->cs, false, false, true);
   wildcat_cs_disable_texture_unit(&wvr->cs, 1);
   wildcat_cs_bind_texture(&wvr->cs, 0, WC3C_TEX_TARGET_2D, addresses,
                           pot_w, pot_h, 1u, WC3C_TEXFILTER_NEAREST,
                           WC3C_TEXFILTER_NEAREST, WC3C_TEXWRAP_CLAMP_TO_EDGE,
                           WC3C_TEXWRAP_CLAMP_TO_EDGE,
                           WC3C_TEXWRAP_CLAMP_TO_EDGE, 0u,
                           WC3C_TEXENV_REPLACE, WC3C_TEX_BASE_RGBA, 0u);

   /* wildcat_vbuf_fragment_state's defaults with nothing enabled. */
   have_alpha = util_format_has_alpha(color->format);
   memset(&fragment, 0, sizeof(fragment));
   fragment.light_function_emit = 1;
   fragment.depth_func = PIPE_FUNC_ALWAYS;
   fragment.alpha_func = PIPE_FUNC_ALWAYS;
   fragment.blend_func = PIPE_BLEND_ADD;
   fragment.src_rgb = WC3C_BLEND_ONE;
   fragment.dst_rgb = WC3C_BLEND_ZERO;
   fragment.src_alpha = WC3C_BLEND_ONE;
   fragment.dst_alpha = WC3C_BLEND_ZERO;
   if (wvr->cs.dest_alpha_supported) {
      fragment.destination_alpha = 1;
      fragment.alpha_buffer = have_alpha;
      fragment.color_write_mask =
         wildcat_vbuf_fragment_write_mask(PIPE_MASK_RGBA, have_alpha);
   }
   if (wildcat_cs_begin(&wvr->cs, map.target_width, map.target_height,
                        &fragment))
      goto out;
   top = wildcat_vbuf_box_target_top(wvr, &box);
   {
      /* NDC as wildcat_vbuf_pack_vertex computes it with flip_y clear: the
       * framebuffer spans bottom-origin target rows [y_off, y_off + fb h),
       * so target row `top` from the top is bottom-origin row
       * y_off + fb h - top. */
      const float edge_top = (float)(map.y_off + fb->height - top);
      const float x0 = 2.0f * (float)box.x / (float)map.map_width - 1.0f;
      const float x1 = 2.0f * (float)(box.x + w) / (float)map.map_width -
                       1.0f;
      const float y_top = 2.0f * edge_top / (float)map.map_height - 1.0f;
      const float y_bot = 2.0f * (edge_top - (float)h) /
                          (float)map.map_height - 1.0f;
      const float s1 = (float)w / (float)pot_w;
      const float t1 = (float)h / (float)pot_h;
      const float corner[6][4] = {
         { x0, y_top, 0.0f, 0.0f }, { x0, y_bot, 0.0f, t1 },
         { x1, y_top, s1, 0.0f },   { x1, y_top, s1, 0.0f },
         { x0, y_bot, 0.0f, t1 },   { x1, y_bot, s1, t1 },
      };
      const bool rgba = wvr->cs.rgba_vertices;
      const unsigned position = 2u + (rgba ? 4u : 3u);
      uint32_t stride, iva;
      uint32_t *packed;

      if (wildcat_cs_texcoords(&wvr->cs) != 2u ||
          !wc3c_vertex_layout(2u, rgba, &stride, &iva) ||
          !wildcat_cs_room_for(&wvr->cs, 6u))
         goto out;
      packed = wildcat_cs_triangle_payload(&wvr->cs, 6u);
      if (!packed)
         goto out;
      for (unsigned v = 0; v < 6; v++) {
         uint32_t *o = packed + (size_t)v * stride;

         wildcat_pack_float(&o[0], corner[v][2]);
         wildcat_pack_float(&o[1], corner[v][3]);
         for (unsigned c = 0; c < (rgba ? 4u : 3u); c++)
            wildcat_pack_float(&o[2 + c], 1.0f);
         wildcat_pack_float(&o[position], corner[v][0]);
         wildcat_pack_float(&o[position + 1], corner[v][1]);
         wildcat_pack_float(&o[position + 2], 0.0f);
      }
      if (wildcat_cs_commit_triangle_payload(&wvr->cs, 6u))
         goto out;
   }
   /* Complete before the allocation goes back and before ownership moves. */
   if (wildcat_cs_finish(&wvr->cs))
      goto out;
   ok = true;
out:
   if (transfer)
      pipe->texture_unmap(pipe, transfer);
   /* Nothing may sample the freed allocation: every draw re-syncs its units,
    * but a stale bind must not survive even one that does not. */
   wildcat_cs_disable_texture(&wvr->cs);
   if (allocated)
      wildcat_cs_tex_free(&wvr->cs, WC3C_TEX_TARGET_2D, address, pot_w,
                          pot_h, 1u, DRM_WILDCAT_TEX_FORMAT_RGBA8);
   free(texels);
   return ok;
}

/*
 * A partial readback made softpipe's copy current inside `region` only.  When
 * the push of that plane then fails, softpipe keeps it, so the rest must come
 * from the hardware -- which still holds it, the draw having touched nothing
 * outside -- before anything trusts the copy.  The fill runs while the plane
 * is marked native, which is what makes wildcat_texture_map fill from the
 * hardware at all.
 */
static void
wildcat_vbuf_fill_outside(struct pipe_context *pipe,
                          struct wildcat_vbuf_render *wvr, bool depth,
                          const struct pipe_box *region)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   struct pipe_resource *resource =
      depth ? fb->zsbuf.texture : fb->cbufs[0].texture;
   const int fw = fb->width, fh = fb->height;
   const int x0 = region->x, y0 = region->y;
   const int x1 = region->x + region->width, y1 = region->y + region->height;
   const int rect[4][4] = {
      { 0, 0, fw, y0 }, { 0, y1, fw, fh - y1 },
      { 0, y0, x0, y1 - y0 }, { x1, y0, fw - x1, y1 - y0 },
   };

   if (depth)
      wildcat_vbuf_mark_native_depth(wvr);
   else
      wildcat_vbuf_mark_native_color(wvr);
   for (unsigned i = 0; i < 4; i++) {
      struct pipe_transfer *transfer = NULL;
      struct pipe_box box;

      if (rect[i][2] <= 0 || rect[i][3] <= 0)
         continue;
      box.x = rect[i][0];
      box.y = rect[i][1];
      box.z = depth ? fb->zsbuf.first_layer : fb->cbufs[0].first_layer;
      box.width = rect[i][2];
      box.height = rect[i][3];
      box.depth = 1;
      if (pipe->texture_map(pipe, resource, 0, PIPE_MAP_READ, &box,
                            &transfer))
         pipe->texture_unmap(pipe, transfer);
   }
   if (depth) {
      /* Region plus the four bands is the whole plane. */
      wvr->shadow_depth_clear_pending = false;
      wildcat_vbuf_mark_software_depth(wvr, resource);
   } else {
      wildcat_vbuf_mark_software_color(wvr, resource);
   }
}

/*
 * After a divert: push every plane softpipe now owns back to the hardware.
 * `region` is the draw's rectangle, or the whole framebuffer; `*_partial`
 * says a plane was read back for `region` only, so it may go back as that
 * rectangle and must be completed if it cannot.
 */
static void
wildcat_vbuf_push_back(struct pipe_context *pipe,
                       struct wildcat_vbuf_render *wvr,
                       const struct pipe_box *region,
                       bool color_partial, bool depth_partial)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   struct pipe_resource *color = fb->nr_cbufs ? fb->cbufs[0].texture : NULL;
   struct pipe_resource *zs = fb->zsbuf.texture;
   bool push_color = color && wvr->software_color == color;
   bool push_depth = zs && wvr->software_depth == zs &&
                     wvr->cs.zs_write_supported;
   struct pipe_box full;
   int64_t t0;

   if ((!push_color && !push_depth) || !wildcat_vbuf_pushback_eligible(wvr))
      return;
   wildcat_vbuf_full_box(fb, &full);
   t0 = os_time_get_nano();
   /* A deferred depth clear the shadow never received cannot go back
    * whole; a partial plane is current inside its rectangle by
    * construction. */
   if (push_depth && !depth_partial && wvr->shadow_depth_clear_pending)
      push_depth = false;
   if (push_depth) {
      if (!(wildcat_pushback_fail_mask() & 2u) &&
          wildcat_vbuf_push_depth(pipe, wvr,
                                  depth_partial ? region : &full)) {
         wildcat_vbuf_mark_native_depth(wvr);
         wildcat_drops.push_depth++;
      } else {
         wildcat_drops.push_depth_failed++;
         if (depth_partial)
            wildcat_vbuf_fill_outside(pipe, wvr, true, region);
      }
   }
   if (push_color) {
      if (!color_partial && wildcat_shadow_clear_find(wvr, color))
         wildcat_vbuf_materialize_shadow_color_res(pipe, wvr, color);
      if (!(wildcat_pushback_fail_mask() & 1u) &&
          wildcat_vbuf_push_color(pipe, wvr, color,
                                  color_partial ? region : &full)) {
         wildcat_vbuf_mark_native_color(wvr);
         wildcat_drops.push_color++;
      } else {
         wildcat_drops.push_color_failed++;
         if (color_partial)
            wildcat_vbuf_fill_outside(pipe, wvr, false, region);
      }
   }
   wildcat_drops.push_ns += os_time_get_nano() - t0;
   if (color_partial || depth_partial)
      wildcat_drops.push_pixels += (uint64_t)region->width * region->height;
   else
      wildcat_drops.push_pixels += (uint64_t)fb->width * fb->height;
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: push-back after a divert: %dx%d at %d,%d%s: "
                "colour %s, depth %s (%.1f ms)\n",
                region->width, region->height, region->x, region->y,
                color_partial || depth_partial ? "" : " (whole)",
                !push_color ? "-" :
                   wvr->software_color == color ? "FAILED" : "native",
                !push_depth ? "-" :
                   wvr->software_depth == zs ? "FAILED" : "native",
                (os_time_get_nano() - t0) / 1e6);
}

/*
 * Recover the MODELVIEW for a fogged draw (ABI 1.32).
 *
 * The engine derives the fog coordinate in eye space, so it needs the modelview
 * on its own.  st/mesa does not hand it over as pipe state -- there is no
 * fixed-function transform in Gallium -- but it does compile it into the vertex
 * program, and the fog chain there names it: see wc_hwtl_fog_step.  So the same
 * reader that already lifts the MVP out of the tokens lifts this too.
 *
 * `prog->modelview` is four COLUMNS (CONST[b+j] multiplies input component j);
 * the stream wants row-major for a column vector, which is the transpose, the
 * same way wc_hwtl_prog_slot builds the position map.
 *
 * This runs the recogniser a second time for a fogged draw, which is a token
 * walk on a path that is already emitting a 33-word ramp per frame.  It is done
 * HERE rather than inside the geometry path because the answer decides whether
 * the draw may use the hardware at all, and that decision has to be made before
 * anything is emitted.
 */
static bool
wildcat_vbuf_fog_modelview(struct wildcat_vbuf_render *wvr,
                           struct softpipe_context *sp)
{
   struct wc_hwtl_prog prog;
   unsigned i, j;

   if (!wildcat_hwtl_enabled() || !wvr->cs.hwtl_supported)
      return false;
   if (!wc_hwtl_recognise(sp->draw, &prog) || !prog.modelview) {
      /*
       * ABI 1.74: a LIT fogged program.  The unlit reader refuses it, but
       * the modelview is still in its constant buffer: ffvertex's
       * build_fog() takes eye z from get_eye_position(), which loads all
       * four STATE_MODELVIEW_MATRIX_TRANSPOSE rows, and the semantics
       * reader recorded their slots (sem->mv_t).  mv_t[j] is COLUMN j of
       * the modelview, exactly like the unlit chain's CONST[b+j], so the
       * transpose below is the same one.  Only on a kernel that takes the
       * pair -- otherwise fog_ok stays false and the draw diverts to
       * softpipe as it always did.
       */
      const struct draw_context *draw = sp->draw;
      const struct draw_buffer_info *cb =
         &draw->pt.user.constants[MESA_SHADER_VERTEX][0];
      const struct wc_vs_semantics *sem;
      const float (*c)[4];
      unsigned cslots;

      if (!draw->vs.vertex_shader || !cb->ptr || cb->size < 16u)
         return false;
      sem = wc_vs_semantics_find(wvr, draw->vs.vertex_shader->state.tokens);
      if (!sem)
         return false;
      /*
       * ABI 1.81: an UNLIT fogged program the reader refuses -- texgen's,
       * whose coordinate code the token reader does not take -- has the
       * same rows.  Every program here is ffvertex's (no programmable
       * vertex API is exposed), whose fog distance is the GL modelview's
       * eye z, so they are the fog matrix whatever else it computes.
       */
      if (sem->lit ?
          (!wvr->cs.lit_fog_supported || !wildcat_lit_fog_enabled() ||
           !wvr->cs.lighting_supported || !wildcat_lighting_enabled()) :
          !wvr->cs.texgen_fog_supported)
         return false;
      c = (const float (*)[4])cb->ptr;
      cslots = cb->size / 16u;
      for (j = 0; j < 4; j++)
         if (sem->mv_t[j] < 0 || (unsigned)sem->mv_t[j] >= cslots)
            return false;
      for (i = 0; i < 4; i++)
         for (j = 0; j < 4; j++) {
            const float v = c[sem->mv_t[j]][i];

            if (!isfinite(v))
               return false;
            wvr->fog_modelview[i * 4 + j] = v;
         }
      return true;
   }
   for (i = 0; i < 4; i++)
      for (j = 0; j < 4; j++)
         wvr->fog_modelview[i * 4 + j] = prog.modelview[j * 4 + i];
   return true;
}

static void
wildcat_draw_vbo(struct pipe_context *pipe, const struct pipe_draw_info *info,
                 unsigned drawid_offset,
                 const struct pipe_draw_indirect_info *indirect,
                 const struct pipe_draw_start_count_bias *draws,
                 unsigned num_draws);

/* The raw index at `i`, before the bias: what primitive restart compares. */
static unsigned
wc_hwtl_raw_index(const struct pipe_draw_info *info, const void *idx,
                  unsigned i)
{
   switch (info->index_size) {
   case 1:
      return ((const uint8_t *)idx)[i];
   case 2:
      return ((const uint16_t *)idx)[i];
   default:
      return ((const uint32_t *)idx)[i];
   }
}

/*
 * One GL call can be several independent draws: the ranges of a multi-draw
 * (immediate mode's glBegin/glEnd groups reach the driver this way too), the
 * runs between primitive-restart indices, and the copies of an instanced
 * draw -- fixed function reads no instance ID, so every copy is the same draw
 * unless an attribute advances per instance, which the attribute resolution
 * declines.  The engine takes them one at a time; before this only a lone
 * draw was offered to it, so every multi-draw ran on the draw module, and a
 * fogged one lost its fog there.
 *
 * Returns false only when the FIRST draw was declined with nothing emitted:
 * the caller then sends the whole call wherever a declined draw goes.  A later
 * decline (a range the engine cannot frame, or whose positions have a w that
 * is not 1) sends just that range there, through wildcat_draw_vbo with the
 * engine attempt skipped, and the ranges after it are offered to the engine
 * again.
 */
static bool
wildcat_hwtl_draw_multi(struct pipe_context *pipe,
                        struct wildcat_vbuf_render *wvr,
                        const struct pipe_draw_info *info,
                        unsigned drawid_offset,
                        const struct pipe_draw_start_count_bias *draws,
                        unsigned num_draws)
{
   struct pipe_draw_info one = *info;
   const void *idx = NULL;
   unsigned taken = 0, inst, k;

   if (num_draws == 1 && info->instance_count == 1 &&
       !info->primitive_restart)
      return wildcat_hwtl_draw(wvr, info, &draws[0]);

   one.instance_count = 1;
   one.primitive_restart = false;
   if (info->primitive_restart && info->index_size) {
      idx = info->has_user_indices ? info->index.user :
            (info->index.resource ?
             softpipe_resource_data(info->index.resource) : NULL);
      if (!idx) {
         wildcat_hwtl_fallback(wvr, "an unmapped index buffer");
         return false;
      }
   }
   for (inst = 0; inst < info->instance_count; inst++) {
      one.start_instance = info->start_instance + inst;
      for (k = 0; k < num_draws; k++) {
         const unsigned end = draws[k].start + draws[k].count;
         unsigned i = draws[k].start, run_start = draws[k].start;

         /* Without restart the loop below runs once, for the whole range. */
         for (;;) {
            struct pipe_draw_start_count_bias run = draws[k];

            if (idx) {
               while (i < end &&
                      wc_hwtl_raw_index(info, idx, i) != info->restart_index)
                  i++;
               run.start = run_start;
               run.count = i - run_start;
            }
            if (run.count) {
               if (wildcat_hwtl_draw(wvr, &one, &run)) {
                  taken++;
               } else if (!taken) {
                  return false;
               } else {
                  wildcat_drops.multi_handed_back++;
                  wvr->hwtl_skip = true;
                  wildcat_draw_vbo(pipe, &one, drawid_offset +
                                   (info->increment_draw_id ? k : 0),
                                   NULL, &run, 1);
                  wvr->hwtl_skip = false;
               }
            }
            if (!idx || i >= end)
               break;
            run_start = ++i;
         }
      }
   }
   if (!taken)
      return false;
   wildcat_drops.multi_calls++;
   wildcat_drops.multi_draws += taken;
   return true;
}

static void
wildcat_draw_vbo(struct pipe_context *pipe, const struct pipe_draw_info *info,
                 unsigned drawid_offset,
                 const struct pipe_draw_indirect_info *indirect,
                 const struct pipe_draw_start_count_bias *draws,
                 unsigned num_draws)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);

   if (wvr && wvr->software_render) {
      wvr->fallback_draw_vbo(pipe, info, drawid_offset, indirect, draws,
                             num_draws);
      return;
   }

   /* Softpipe checks this in its draw entry, but both native paths bypass it.
    * A false predicate must suppress the draw before either path submits. */
   if (wvr && !softpipe_check_render_cond(wvr->softpipe))
      return;

   if (wvr)
      wildcat_vbuf_recheck_scanout_before_render(wvr);

   /* See wildcat_line_stipple_hw_enabled: the draw module's stipple stage
    * stays out of independent stippled GL_LINES.  The setter flushes, so it
    * runs only on a change. */
   if (wvr) {
      const struct pipe_rasterizer_state *r = wvr->softpipe->rasterizer;
      const bool stage = !(info->mode == MESA_PRIM_LINES && r &&
                           r->line_stipple_enable && !r->line_smooth &&
                           wvr->cs.points_lines_supported &&
                           !wvr->cs.msaa_active &&
                           wildcat_line_stipple_hw_enabled());

      if (wvr->softpipe->draw->pipeline.line_stipple != stage)
         draw_enable_line_stipple(wvr->softpipe->draw, stage);
   }

   if (wvr) {
      struct softpipe_context *sp = wvr->softpipe;
      const struct pipe_framebuffer_state *fb = &sp->framebuffer;
      const struct pipe_blend_state *blend = sp->blend;
      const struct pipe_depth_stencil_alpha_state *dsa = sp->depth_stencil;
      /*
       * Colour logic operations.  ABI 1.34 carries them in hardware --
       * CG_DLCTRL's two ternary-ROP selectors, and the GL enum's low nibble IS
       * the code -- so this diverts only against an older kernel, or with
       * WILDCAT_LOGICOP=0, which is the reference arm.
       *
       * Retired the way polygon stipple was: the term stays, the
       * fallback stays, and one build can A/B the two.
       */
      bool logicop_state = blend && blend->logicop_enable;
      bool logicop = logicop_state &&
                     !(wvr->cs.logicop_supported && wildcat_logicop_enabled());
      /*
       * The stencil test.  ABI 1.34 carries it too -- CG_STENCTRL's comparison
       * and three operation fields, CG_STEN's write mask, geometry-mode bit 24
       * as the enable.
       *
       * The extra condition is the OWNERSHIP boundary, and it is the reason
       * this needed a kernel readback rather than just a register: the
       * hardware's stencil planes and softpipe's shadow zs surface are two
       * copies, and a draw may only use the hardware ones while those planes
       * are authoritative.  Depth and stencil ownership are independent;
       * DRM_WILDCAT_READBACK_STENCIL lets a software consumer refresh the
       * stencil half without requiring the depth half to be native too.
       *
       * Two-sided stencil is GL 2.0 and stays here: the hardware has one state
       * tuple, so there is nothing to express it with.
       */
      bool stencil_state = dsa && dsa->stencil[0].enabled;
      /*
       * THE HARDWARE MAY ONLY TEST STENCIL PLANES IT HAS ACTUALLY WRITTEN.
       *
       * This is the condition that closes the chain, and leaving it out cost
       * nine piglit tests.  The register semantics being proved says nothing
       * about who INITIALISED the buffer: `glClear(GL_STENCIL_BUFFER_BIT)` takes
       * the hardware path only when this framebuffer is the bound target, the
       * clear is unscissored, the mask lets something through and so on -- and
       * when it declines, softpipe clears its shadow and the hardware planes
       * keep whatever was in them.  A native draw testing stencil then compares
       * against uninitialised planes.
       *
       * `fbo-depthstencil default_fb clear` is precisely that shape: its clear
       * went to software, its draw went to hardware, and the probe read black
       * where it wanted green -- one native batch submitted, no divert counter
       * moved, nothing rejected.
       *
       * So require native_stencil, which is set only by an operation that really
       * put stencil on the hardware (a successful native stencil clear, or a
       * native draw whose stencil operations write) and dropped whenever
       * software writes the zs resource.  Hardware stencil is then exactly as
       * wide as hardware ownership, and never wider.
       */
      bool stencil = stencil_state &&
                     !(wvr->cs.stencil_supported &&
                       wvr->cs.stencil_readback_supported &&
                       wildcat_stencil_enabled() &&
                       !dsa->stencil[1].enabled &&
                       fb->zsbuf.texture &&
                       wvr->native_stencil == fb->zsbuf.texture);
      /*
       * Polygon stipple.  ABI 1.33 carries it in hardware -- opcode 0x67
       * LoadPolygonStipple transports the 32-word mask and Cougar register 7
       * arms the unit -- so this diverts only when the kernel is older than
       * that, when WILDCAT_PSTIPPLE=0 asks for the reference arm, or when the
       * draw module is still the one applying the pattern.
       *
       * The last case is the one that matters for correctness: the draw
       * module's own stipple stage is gated out of the pipeline only while the
       * hardware can carry the pattern, so if it is still in there the pattern
       * would be lowered into the fragment shader and this draw must not claim
       * to stipple.
       *
       * Ignoring the state is not merely a lost pattern, it draws fragments GL
       * says are discarded -- gl-1.0-no-op-paths sets a stipple that rejects
       * every fragment and expects the frame to stay black -- so the divert
       * stays as the fallback rather than being dropped.
       */
      bool poly_stipple_state = sp->rasterizer &&
                                sp->rasterizer->poly_stipple_enable;
      bool poly_stipple = poly_stipple_state && !wvr->poly_stipple_hw;
      /*
       * Separate RGB and alpha blend EQUATIONS.  One Cougar blend-control word
       * carries both -- the RGB code in bits 31:28 and the alpha code in bits
       * 23:20, which is why the vendor's five proved words are 0x00000000,
       * 0x10100000, 0x20200000, 0x30301111 and 0x40401111: the code appears
       * twice.  So a split pair is *probably* expressible by writing two
       * different codes, but MIN and MAX additionally force all four factor
       * nibbles to ONE, and what the hardware does when one half wants that
       * and the other half wants real factors is NOT proved by anything in the
       * vendor stream we have.  Writing a guess into a register is exactly what
       * CLAUDE.md forbids.
       *
       * Until it is proved, divert.  Before this, wildcat_vbuf_fragment_state()
       * refused the pair and the batch was DROPPED -- gl-1.0-blend-func lost
       * 2414 quads that way, drawing nothing at all where GL asked for a blend
       * it could have had in software.
       */
      bool blend_equation_split = blend && blend->rt[0].blend_enable &&
                                  blend->rt[0].rgb_func !=
                                     blend->rt[0].alpha_func;
      bool samples_depth;
      bool shader_writes_depth, shader_writes_stencil;
      bool stencil_depth_equal;
      bool counting_query, depth_clamp;
      bool second_color, fog, texture_program, bitmap_fragment, other_divert;
      /* The separate-specular program: native only on the lit engine path. */
      bool sepspec_engine_only = false;
      bool uses_depth = wildcat_vbuf_draw_uses_depth(wvr);
      bool uses_stencil = wildcat_vbuf_draw_uses_stencil(wvr);
      bool writes_depth = wildcat_vbuf_draw_writes_depth(wvr);
      bool writes_stencil = wildcat_vbuf_draw_writes_stencil(wvr);
      bool software_color = fb->nr_cbufs && fb->cbufs[0].texture &&
                            wvr->software_color == fb->cbufs[0].texture;
      bool hidden_unavailable =
         wildcat_vbuf_fb_is_windowed_display(wvr, fb) &&
         !wvr->cs.hidden_draw;
      bool software_depth = uses_depth && fb->zsbuf.texture &&
                            wvr->software_depth == fb->zsbuf.texture;
      /* The native stores cannot preserve floating-point colour or depth.
       * Keep these attachments in softpipe even before a software clear. */
      bool float_target = (fb->nr_cbufs && fb->cbufs[0].texture &&
                           util_format_is_float(fb->cbufs[0].format)) ||
                          (fb->zsbuf.texture &&
                           util_format_is_float(fb->zsbuf.format));

      /* The shader variant owns the authoritative writes_z bit.  Validate it
       * before deciding whether st/mesa's depth DrawPixels quad can stay on
       * the fixed-function native path. */
      wildcat_sp_update_derived_native(wvr, sp, u_reduced_prim(info->mode));
      shader_writes_depth =
         sp->fs_variant && sp->fs_variant->info.writes_z;
      shader_writes_stencil =
         sp->fs_variant && sp->fs_variant->info.writes_stencil;
      /* The native rasterizer never reaches softpipe's sample counter. */
      counting_query = sp->active_query_count ||
                       sp->active_statistics_queries;
      /* Native clipping cannot clamp fragments outside the near/far planes.
       * The draw module and softpipe together implement this rasterizer state. */
      depth_clamp = sp->rasterizer &&
                    (!sp->rasterizer->depth_clip_near ||
                     !sp->rasterizer->depth_clip_far);
      samples_depth = wildcat_vbuf_draw_samples_depth(sp);
      /* Native CLEAR rounds its depth to the geometry pipeline's float32
       * precision, so EQUAL after a clear can use the hardware stencil path. */
      stencil_depth_equal = false;
      second_color = wildcat_vbuf_fs_uses_second_color(sp);
      /*
       * ABI 1.52: the separate-specular MODULATE program is the one COLOR[1]
       * reader the engine can run -- the lit hardware path arms the four
       * words.  ONLY that path: the draw module's vertex carries one colour,
       * so a draw the engine path declines lost its specular there (glwclight
       * sepspec2s read the folded 64/64/64 for GL's 255/255/255).  Such a
       * draw goes to softpipe instead, as a fogged one does.
       */
      if (second_color) {
         struct wildcat_texenv_program t;

         if (wildcat_vbuf_texenv_sepspec_program(sp->fs_variant, 0, &t)) {
            second_color = false;
            sepspec_engine_only = true;
         }
      }
      /*
       * C3 (GL 1.3 closure): a cube sampler asking for mipmapped
       * minification.  There is no vendor mipmapped-cube hardware path --
       * Solaris's bind forces the cube's max-level field to 0 and its
       * allocator sizes texel*W*H*6, one level per face; RHEL3's cube arm
       * likewise pins slots 0..5 as faces (docs/11-textures.md section 11.7) --
       * and this driver's own mip chain spends the very map slots the six
       * faces occupy.  Sampling level 0 under a mipmap filter is silently
       * wrong (arb_texture_cube_map@cubemap: 216 wrong probes), so such
       * draws render on softpipe.  Bound state is the witness rather than
       * the fragment tokens: a bound-but-unsampled mipmapped cube merely
       * costs an unneeded divert, never a wrong pixel.
       */
      bool cube_mipmap = false, two_unit_mipmap = false, mipmap_3d = false;
      bool cube_mirror = false, lod_bias = false;
      bool wide_sampler = false;
      for (unsigned ci = 0;
           ci < sp->num_sampler_views[MESA_SHADER_FRAGMENT]; ci++) {
         const struct pipe_sampler_view *cv =
            sp->sampler_views[MESA_SHADER_FRAGMENT][ci];
         const struct pipe_sampler_state *cs =
            ci < sp->num_samplers[MESA_SHADER_FRAGMENT] ?
               sp->samplers[MESA_SHADER_FRAGMENT][ci] : NULL;

         /* The native upload quantizes float and signed-normalized values
          * to UNORM. A disabled GL texture may leave its old view bound;
          * only sampled units matter. */
         if (cv && (util_format_is_snorm(cv->format) ||
                    util_format_is_float(cv->format)) &&
             (!sp->fs_variant ||
              (sp->fs_variant->info.samplers_declared & (1u << ci))))
            wide_sampler = true;

         if (cv && cv->target == PIPE_TEXTURE_CUBE && cs &&
             cs->min_mip_filter != PIPE_TEX_MIPFILTER_NONE)
            cube_mipmap = true;
         /* The texture sync refuses a mirrored cube, and a refused unit is
          * drawn untextured; the draw belongs on softpipe instead. */
         if (cv && cv->target == PIPE_TEXTURE_CUBE && cs &&
             (wildcat_vbuf_wrap_mirrored(cs->wrap_s) ||
              wildcat_vbuf_wrap_mirrored(cs->wrap_t)))
            cube_mirror = true;
         if (cv && cs && cs->lod_bias != 0.0f &&
             (cs->min_mip_filter != PIPE_TEX_MIPFILTER_NONE ||
              cs->min_img_filter != cs->mag_img_filter) &&
             !wildcat_vbuf_lod_bias(wvr))
            lod_bias = true;
         /*
          * The same trap for two units without ABI 1.94: each binds level 0
          * alone, so a minified draw would sample it under a filter GL says
          * must take a smaller level.
          */
         if (ci < 2 && cv && cs && sp->fs_variant &&
             sp->fs_variant->info.samplers_declared == 3u &&
             cs->min_mip_filter != PIPE_TEX_MIPFILTER_NONE &&
             cv->u.tex.last_level > cv->u.tex.first_level &&
             !wildcat_vbuf_two_unit_mipmap(wvr))
            two_unit_mipmap = true;
         /* And a 3D texture without ABI 1.95, bound at its base level. */
         if (cv && cs && cv->target == PIPE_TEXTURE_3D &&
             cs->min_mip_filter != PIPE_TEX_MIPFILTER_NONE &&
             cv->u.tex.last_level > cv->u.tex.first_level &&
             !wildcat_vbuf_mipmap_3d(wvr))
            mipmap_3d = true;
      }
      fog = wildcat_vbuf_fs_uses_fog(sp);
      /*
       * Hardware fog, ABI 1.31/1.32, plus ABI 1.37 for a textured program.
       * Everything has to line up: the applicable kernel feature, the
       * recognized fragment token pattern, readable constants, and
       * -- since 1.32 -- a modelview recovered from the VERTEX program.  If any
       * of them is missing the draw diverts exactly as before, which is what
       * keeps this a strict improvement.
       *
       * The vertex reader is usable here because softpipe_update_derived has
       * already run just above (for writes_z), so draw->vs and the mapped
       * vertex constants are this draw's.
       */
      wvr->fog_ok = false;
      wvr->fog_decline = NULL;
      if (fog) {
         if (!wvr->cs.fog_supported || !wildcat_fog_enabled())
            wvr->fog_decline = "hardware fog is off (no kernel feature, or "
                               "WILDCAT_FOG=0)";
         else if (!wildcat_vbuf_fog_program_memo(wvr, sp->fs_variant,
                                                 &wvr->fog_prog,
                                                 wvr->cs.textured_fog_supported))
            wvr->fog_decline = "the fragment program is not a recognised fog "
                               "shape";
         else if (!wildcat_vbuf_fog_state(wvr, &wvr->fog_prog,
                                          &wvr->fog_scale, &wvr->fog_bias,
                                          &wvr->fog_color))
            wvr->fog_decline = "the fog constants are not a usable range "
                               "or density";
         else if (!wildcat_vbuf_fog_modelview(wvr, sp))
            wvr->fog_decline = "no modelview readable from the vertex "
                               "program";
         else
            wvr->fog_ok = true;
      }
      if (wvr->fog_ok) {
         if (wildcat_trace_enabled()) {
            static bool announced;

            if (!announced) {
               announced = true;
               mesa_logw("wildcat: hardware fog: scale %.3f bias %.3f colour "
                         "%06x (from FS constants %d/%d/%d)\n",
                         wvr->fog_scale, wvr->fog_bias, wvr->fog_color,
                         wvr->fog_prog.params_slot,
                         wvr->fog_prog.fog_color_slot,
                         wvr->fog_prog.frag_color_slot);
            }
         }
      }
      texture_program = wildcat_vbuf_fs_texture_unexpressible(
         sp, wvr, u_reduced_prim(info->mode));
      /* The native bitmap upload turns the R8 coverage mask into alpha and
       * uses the single hardware alpha test to discard zero bits.  A user
       * alpha predicate needs a second test, and blending needs the saved
       * raster alpha after coverage discard.  Recognize the same bitmap
       * shader and R8 view as sync_texture_unit before either native draw
       * path can reach fragment_state and silently drop the batch. */
      bitmap_fragment = false;
      if ((blend && blend->rt[0].blend_enable) ||
          (dsa && dsa->alpha_enabled && dsa->alpha_func != PIPE_FUNC_ALWAYS)) {
         const unsigned samplers = sp->fs_variant ?
            sp->fs_variant->info.samplers_declared : 0;

         if (samplers == 1u || samplers == 2u) {
            const unsigned unit = samplers == 2u;
            const struct pipe_sampler_view *view =
               unit < sp->num_sampler_views[MESA_SHADER_FRAGMENT] ?
               sp->sampler_views[MESA_SHADER_FRAGMENT][unit] : NULL;

            bitmap_fragment = view && view->format == PIPE_FORMAT_R8_UNORM &&
               wildcat_vbuf_bitmap_mask_memo(wvr, sp->fs_variant, unit);
         }
      }
      /*
       * Every divert reason EXCEPT fog.  Fog is decided below, because it is
       * the one reason that depends on whether the geometry path takes the
       * draw.
       */
      /* Native submission writes exactly one colour target.  A depth-only
       * FBO or independent draw buffers must stay in softpipe rather than
       * reaching target selection and dropping the batch. */
      other_divert = fb->nr_cbufs != 1 || hidden_unavailable ||
                     logicop || stencil ||
                     poly_stipple || second_color ||
                     blend_equation_split || texture_program ||
                     bitmap_fragment || cube_mipmap ||
                     two_unit_mipmap || mipmap_3d || cube_mirror || lod_bias ||
                     wide_sampler || float_target ||
                     shader_writes_depth || shader_writes_stencil ||
                     samples_depth ||
                     stencil_depth_equal || counting_query || depth_clamp ||
                     software_color || software_depth;

      /*
       * The geometry path is attempted HERE, before the divert decision rather
       * than after it, and the reason is fog.
       *
       * A fogged draw can only be fogged by the geometry engine: the draw module
       * pre-transforms the vertices and sends no matrix, so there is no eye
       * space for the engine to derive a fog coordinate from.  When the geometry
       * path declines a fogged draw -- `fog-modes` declines every one of them,
       * with "the position array is not 2 or 3 floats" -- the draw must go to
       * SOFTPIPE, which fogs correctly on the CPU.  Letting it reach the draw
       * module instead silently drops the fog, which is what took `fog-modes`
       * from pass to fail.
       *
       * Guarded by `other_divert` so this cannot draw something that was going
       * to be diverted for an unrelated reason; with that guard the behaviour
       * for every non-fogged draw is exactly what it was when this attempt sat
       * after the divert block.  Every decline happens before the command
       * stream is touched, so the divert below starts from clean state.
       */
      if (!other_divert && (!fog || wvr->fog_ok) &&
          wildcat_hwtl_enabled() && (num_draws > 1 || draws[0].count) &&
          !indirect && info->instance_count) {
         /*
          * softpipe's own preamble, because the hardware path reads the derived
          * state -- the mapped constants and the vertex shader the probe runs --
          * directly.  A range wildcat_hwtl_draw_multi handed back skips the
          * attempt: the engine already declined it.
          */
         if (!wvr->hwtl_skip) {
            wildcat_sp_update_derived_native(wvr, sp,
                                             u_reduced_prim(info->mode));
            if (wildcat_hwtl_draw_multi(pipe, wvr, info, drawid_offset,
                                        draws, num_draws))
               return;
         }
         /*
          * Declined.  Clearing fog_ok turns this into an ordinary fog divert
          * below, attributed to the `fog` counter like any other.
          */
         if (wvr->fog_ok)
            wvr->fog_decline = "the geometry path declined it (see the "
                               "hardware T&L census)";
         wvr->fog_ok = false;
      }
      /* Not drawn on the engine: the draw module has no second colour. */
      if (sepspec_engine_only)
         second_color = true;

      if (other_divert || second_color || (fog && !wvr->fog_ok)) {
         struct pipe_resource *color =
            fb->nr_cbufs ? fb->cbufs[0].texture : NULL;
         bool writes_color = wildcat_vbuf_draw_writes_color(wvr);
         bool color_was_native, depth_was_native, have_region = false;
         struct pipe_box region;

         /* Attribute the divert.  The first one matters most: the two
          * ownership reasons are consequences, so the reason that appears
          * before them is the one that moved this client to the CPU. */
         if (texture_program)
            wildcat_drops.soft_texture_program++;
         if (bitmap_fragment)
            wildcat_drops.soft_bitmap_fragment++;
         if (cube_mipmap)
            wildcat_drops.soft_cube_mipmap++;
         if (two_unit_mipmap)
            wildcat_drops.soft_two_unit_mipmap++;
         if (mipmap_3d)
            wildcat_drops.soft_3d_mipmap++;
         if (cube_mirror)
            wildcat_drops.soft_cube_mirror++;
         if (lod_bias)
            wildcat_drops.soft_lod_bias++;
         if (logicop)
            wildcat_drops.soft_logicop++;
         if (stencil)
            wildcat_drops.soft_stencil++;
         if (poly_stipple)
            wildcat_drops.soft_poly_stipple++;
         if (second_color)
            wildcat_drops.soft_second_color++;
         if (fog && !wvr->fog_ok) {
            wildcat_drops.soft_fog++;
            wc_fog_reason_note(wvr->fog_decline ? wvr->fog_decline :
                               "another divert reason came first");
         }
         if (blend_equation_split)
            wildcat_drops.soft_blend_equation++;
         if (shader_writes_depth)
            wildcat_drops.soft_shader_depth++;
         if (samples_depth)
            wildcat_drops.soft_samples_depth++;
         if (stencil_depth_equal)
            wildcat_drops.soft_stencil_depth_equal++;
         if (hidden_unavailable)
            wildcat_drops.soft_hidden_unavailable++;
         if (software_color)
            wildcat_drops.soft_owned_color++;
         if (software_depth)
            wildcat_drops.soft_owned_depth++;
         if (wildcat_trace_enabled()) {
            static bool announced = false;

            if (!announced) {
               announced = true;
               mesa_logw("wildcat: first softpipe divert: logicop=%d "
                         "stencil=%d poly-stipple=%d second-color=%d "
                         "texture-program=%d "
                         "shader-depth=%d depth-sampler=%d "
                         "stencil-depth-equal=%d "
                         "sw-owned-color=%d sw-owned-depth=%d "
                         "(%u draws submitted natively before it)\n",
                         logicop, stencil, poly_stipple, second_color,
                         texture_program,
                         shader_writes_depth, samples_depth,
                         stencil_depth_equal, software_color, software_depth,
                         wildcat_drops.draws_submitted);
            }
         }

         /*
          * Software rasterisation is about to read and write the same
          * surfaces the batch is queued to draw into, and every readback
          * below reads the hardware's pixels.  Both need the batch out first;
          * the readbacks would flush it themselves, but only on the paths
          * that actually take one.
          */
         (void)wildcat_cs_flush(&wvr->cs);

         /*
          * The draw's rectangle, when its planes will be handed back
          * (wildcat_vbuf_push_back).  A plane the hardware owns is then read
          * back and pushed back as that rectangle only.  Stencil has no push,
          * so a draw that writes it keeps the whole-plane readback.
          */
         wildcat_vbuf_full_box(fb, &region);
         color_was_native = writes_color && color &&
                            wvr->native_color == color;
         depth_was_native = (writes_depth || shader_writes_depth) &&
                            fb->zsbuf.texture &&
                            wvr->native_depth == fb->zsbuf.texture &&
                            wvr->cs.zs_write_supported;
         if (!writes_stencil && (color_was_native || depth_was_native) &&
             wildcat_vbuf_pushback_eligible(wvr))
            have_region = wildcat_vbuf_draw_bounds(pipe, wvr, info,
                                                   drawid_offset, indirect,
                                                   draws, num_draws,
                                                   &region);

         if ((uses_depth || uses_stencil || shader_writes_depth) &&
             (wvr->native_depth == fb->zsbuf.texture ||
              wvr->native_stencil == fb->zsbuf.texture)) {
            if (have_region) {
               struct pipe_transfer *transfer = NULL;
               struct pipe_box box = region;

               /* The ZS sync, for the rectangle the draw reads and writes. */
               if (wvr->softpipe->zsbuf_cache)
                  sp_flush_tile_cache(wvr->softpipe->zsbuf_cache);
               box.z = fb->zsbuf.first_layer;
               if (box.width && box.height &&
                   pipe->texture_map(pipe, fb->zsbuf.texture,
                                     fb->zsbuf.level, PIPE_MAP_READ, &box,
                                     &transfer))
                  pipe->texture_unmap(pipe, transfer);
            } else {
               wildcat_vbuf_sync_native_zs(pipe, wvr);
            }
         } else if (uses_depth || shader_writes_depth) {
            wildcat_vbuf_materialize_shadow_depth(pipe, wvr);
         }

         /* A logic operation reads and modifies destination color, so it must
          * share one coherent color resource with the draw.  A mapped
          * DrawPixels stencil image exists only in softpipe's zs
          * resource; there is no proved upload from that backing store to the
          * hardware stencil allocation.  Likewise, the fixed-function native
          * backend cannot consume a fragment shader depth export or a depth
          * sampler view.  Synchronize any hardware-owned color first, then
          * execute those cases against the authoritative softpipe resources. */
         /*
          * Softpipe is about to rasterise against its own colour resource, so
          * a deferred clear has to land first -- the draw covers only part of
          * the surface and everything outside it must still be the clear
          * colour.  When the hardware owns the buffer the map below supplies
          * real content instead, which supersedes the deferral.
          */
         if (color && wvr->native_color != color)
            wildcat_vbuf_materialize_shadow_color(pipe, wvr);

         if (writes_color && color && wvr->native_color == color) {
            const struct pipe_surface *cbuf = &fb->cbufs[0];
            struct pipe_transfer *transfer = NULL;
            struct pipe_box box = region;
            void *ptr = NULL;

            box.z = cbuf->first_layer;
            if (box.width && box.height)
               ptr = pipe->texture_map(pipe, color, cbuf->level,
                                       PIPE_MAP_READ, &box, &transfer);
            if (ptr) {
               pipe->texture_unmap(pipe, transfer);
               /* The shadow now holds the hardware's pixels, which is
                * strictly better than the clear colour it was owed.  A
                * partial fill has already materialised that clear itself
                * (wildcat_texture_map). */
               if (!have_region)
                  wildcat_shadow_clear_forget(wvr, color);
            }
         }

         wvr->software_render = true;
         wildcat_software_render_wvr = wvr;
         draw_set_rasterize_stage(sp->draw, wvr->fallback_stage);
         draw_set_render(sp->draw, sp->vbuf_backend);
         /* Softpipe has no other source for the pattern: put the draw
          * module's own stipple stage back for the duration.  The setter
          * flushes a state change, so the pipeline really is rebuilt with the
          * stage in it -- which is why this is a draw_enable_* call and not a
          * poke at draw->pipeline. */
         if (wvr->poly_stipple_hw)
            draw_enable_poly_stipple(sp->draw, true);
         if (wvr->poly_offset_hw)
            draw_enable_poly_offset_fill(sp->draw, true);
         {
            /* softpipe has only the stage for line stipple either */
            const bool line_stage = sp->draw->pipeline.line_stipple;

            if (!line_stage)
               draw_enable_line_stipple(sp->draw, true);
            wildcat_sp_restore_deferred(wvr);
            wvr->fallback_draw_vbo(pipe, info, drawid_offset, indirect,
                                   draws, num_draws);
            if (!line_stage)
               draw_enable_line_stipple(sp->draw, false);
         }
         if (wvr->poly_stipple_hw)
            draw_enable_poly_stipple(sp->draw, false);
         if (wvr->poly_offset_hw)
            draw_enable_poly_offset_fill(sp->draw, false);
         draw_set_rasterize_stage(sp->draw, wvr->native_stage);
         draw_set_render(sp->draw, &wvr->base);
         wildcat_software_render_wvr = NULL;
         wvr->software_render = false;

         if (writes_color && color) {
            wildcat_vbuf_tex_invalidate_resource(wvr, color);
            wildcat_vbuf_mark_software_color(wvr, color);
         }
         if (writes_depth || shader_writes_depth)
            wildcat_vbuf_mark_software_depth(wvr, fb->zsbuf.texture);
         if (writes_stencil)
            wildcat_vbuf_mark_software_stencil(wvr, fb->zsbuf.texture);
         wildcat_vbuf_push_back(pipe, wvr, &region,
                                have_region && color_was_native,
                                have_region && depth_was_native);
         return;
      }
   }

   /*
    * The geometry path was already attempted inside the block above, where a
    * decline can still become a softpipe divert.  Anything reaching here either
    * has no wvr or was declined for a reason that does not need one.
    */
   if (wvr) {
      wildcat_sp_restore_deferred(wvr);
      wvr->fallback_draw_vbo(pipe, info, drawid_offset, indirect, draws,
                             num_draws);
   }
   else
      softpipe_draw_vbo(pipe, info, drawid_offset, indirect, draws, num_draws);
}

/*
 * glClear on the native target.
 *
 * ABI 1.5's typed fragment clear covers color, depth, or both across the whole
 * live draw target.  This stands in only for a full-surface, unscissored
 * color/depth clear; ABI 1.20 adds the proved RGBA clear mask.  Stencil and
 * additional color attachments stay software-only.
 *
 * Color still reaches software.  A successful native depth clear may defer
 * its softpipe fill; ownership tracking either reads the current hardware
 * samples back or materializes the saved clear before a software consumer.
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
   struct wildcat_vbuf_map map = {0};
   unsigned target_width, target_height;
   uint32_t clear_buffers = 0;
   uint32_t depth_unorm = 0;
   uint32_t argb = 0;
   uint32_t color_mask = 0xffffffff;
   bool alpha_buffer;

   if (!wvr)
      return;
   wildcat_vbuf_recheck_scanout_before_render(wvr);
   alpha_buffer = wvr->cs.dest_alpha_supported &&
      wildcat_vbuf_color_buffer_has_alpha(wvr);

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
    *   - ABI 1.22 now fills the depth shadow on demand, so paying for the same
    *     fill unconditionally at clear time remains wasted work.
    *
    * Measured at 14.1% of a 1280x720 ioquake3 frame -- the largest single
    * symbol in the profile (util_fill_zs_rect).  See
    * docs/15-testing-and-instruments.md section 15.11.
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

   if (!(buffers & (PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH |
                    PIPE_CLEAR_STENCIL)) ||
       (buffers & ~(PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH |
                    PIPE_CLEAR_STENCIL)))
      WILDCAT_CLEAR_SKIP("not a plain colour, depth and/or stencil clear");
   /*
    * ABI 1.34.  A stencil clear is the same packet as the depth one -- CG_STEN
    * is already in its 0x6300c280 register group and was a hardcoded zero,
    * which is exactly the vendor's no-stencil arm -- so this needs the feature
    * and a mask that lets something through.  GL applies glStencilMask to a
    * stencil clear, and Gallium hands that over as stencil_clear_mask; a zero
    * mask clears nothing, so software can have it.
    */
   if ((buffers & PIPE_CLEAR_STENCIL) &&
       (!wvr->cs.stencil_supported ||
        !wvr->cs.stencil_readback_supported ||
        !wildcat_stencil_enabled()))
      WILDCAT_CLEAR_SKIP("kernel has no ABI 1.34 stencil feature");
   if ((buffers & PIPE_CLEAR_STENCIL) && !(stencil_clear_mask & 0xff))
      WILDCAT_CLEAR_SKIP("stencil clear fully masked out");
   if ((buffers & PIPE_CLEAR_STENCIL) &&
       !wvr->softpipe->framebuffer.zsbuf.texture)
      WILDCAT_CLEAR_SKIP("stencil requested but the framebuffer has no zsbuf");
   if ((buffers & (PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL)) ==
          (PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL) &&
       wildcat_shadow_depth_enabled())
      WILDCAT_CLEAR_SKIP("combined ZS clear requested with shadow-depth mode");
   if (!softpipe_check_render_cond(wvr->softpipe))
      WILDCAT_CLEAR_SKIP("render condition");
   if ((buffers & PIPE_CLEAR_COLOR0) &&
       !wvr->cs.dest_alpha_supported &&
       (color_clear_mask & PIPE_MASK_RGB) != PIPE_MASK_RGB)
      WILDCAT_CLEAR_SKIP("partial colour mask");
   if ((buffers & PIPE_CLEAR_DEPTH) && !wvr->cs.depth_supported)
      WILDCAT_CLEAR_SKIP("kernel has no depth feature");
   if ((buffers & PIPE_CLEAR_DEPTH) &&
       !wvr->softpipe->framebuffer.zsbuf.texture)
      WILDCAT_CLEAR_SKIP("depth requested but the framebuffer has no zsbuf");
   if ((buffers & PIPE_CLEAR_DEPTHSTENCIL) &&
       wvr->softpipe->framebuffer.zsbuf.texture &&
       util_format_is_float(wvr->softpipe->framebuffer.zsbuf.format))
      WILDCAT_CLEAR_SKIP("floating-point depth/stencil stays in softpipe");
   if (!wildcat_vbuf_target(wvr, &map))
      WILDCAT_CLEAR_SKIP("no usable render target");
   target_width = map.target_width;
   target_height = map.target_height;
   /* Once hardware owns stencil, every supported software consumer gets the
    * authoritative plane through readback.  Do not create ownership that the
    * readback plan could never service: stretched targets, mip/layer surfaces
    * and non-stencil formats remain wholly in softpipe. */
   if (buffers & PIPE_CLEAR_STENCIL) {
      const struct pipe_surface *zs = &wvr->softpipe->framebuffer.zsbuf;
      const struct util_format_description *desc =
         util_format_description(zs->texture->format);

      if (!map.sub_rect || zs->level || zs->first_layer || zs->last_layer ||
          zs->format != zs->texture->format || !desc ||
          !util_format_has_stencil(desc))
         WILDCAT_CLEAR_SKIP("stencil surface has no exact readback mapping");
   }
   /*
    * The typed CLEAR always covers the whole target, so a scissor is only
    * harmless when it covers the whole framebuffer.  That is the case
    * ioquake3 actually produces: it leaves GL_SCISSOR_TEST on for the entire
    * frame and sets the scissor to the viewport, so a fullscreen view scissors
    * to everything.
    *
    * For a framebuffer that is only a sub-rectangle of the target this clears
    * more of the screen than GL asked for, but never less, and the only region
    * any GL operation can observe is that sub-rectangle -- readback is
    * restricted to it -- so the result GL sees is still exactly a full clear of
    * its framebuffer.
    *
    * A genuine sub-rectangle clear stays software-only.  The vendor does it
    * through a different mechanism entirely -- a kernel clear request carrying
    * the rectangle (__TCClearFlush@0013b427 -> ICDClear@00010dd4), not the
    * bank-0x63 register pair that scissors draws -- and that path is not
    * decompiled, so it is deliberately not implemented here.
    */
   if (scissor_state &&
       (scissor_state->minx > 0 || scissor_state->miny > 0 ||
        scissor_state->maxx < map.fb_width ||
        scissor_state->maxy < map.fb_height))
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
      /*
       * The accepted stencil target is pixel-exact and every supported zs reader
       * now refreshes each hardware-owned plane independently.  Keeping the
       * softpipe stencil clear would be actively wrong: softpipe performs it
       * lazily, and its later write-map would revoke the native ownership this
       * clear is about to establish.  Unsupported surfaces were rejected above,
       * before either owner changed.
       */
      if (hw_clear_ok && (buffers & PIPE_CLEAR_STENCIL))
         sw_buffers &= ~(unsigned)PIPE_CLEAR_STENCIL;
      /*
       * A masked clear is never deferred.  A deferral can end up being run
       * against a resource that is no longer the bound framebuffer, and the
       * only way to fill one of those is through its own map
       * (wildcat_shadow_clear_fill_offscreen), which cannot honour a per-channel
       * write mask.  Masked clears are rare; paying softpipe's fill for them
       * keeps `masked-clear` exact.
       */
      if (hw_clear_ok && (buffers & PIPE_CLEAR_COLOR0) &&
          (color_clear_mask & PIPE_MASK_RGBA) == PIPE_MASK_RGBA &&
          !wildcat_shadow_color_enabled())
         sw_buffers &= ~(unsigned)PIPE_CLEAR_COLOR0;
      /* A software clear preserves the packed resource's unselected plane.
       * Refresh any hardware-owned half before softpipe makes that preservation
       * decision, otherwise a depth-only clear can preserve stale stencil (or
       * vice versa). */
      if (!hw_clear_ok && (sw_buffers & (PIPE_CLEAR_DEPTH |
                                        PIPE_CLEAR_STENCIL)) &&
          (wvr->native_depth == wvr->softpipe->framebuffer.zsbuf.texture ||
           wvr->native_stencil == wvr->softpipe->framebuffer.zsbuf.texture))
         wildcat_vbuf_sync_native_zs(pipe, wvr);
      if (sw_buffers)
         wvr->fallback_clear(pipe, sw_buffers, color_clear_mask,
                             stencil_clear_mask, scissor_state, color, depth,
                             stencil);
      if (sw_buffers & PIPE_CLEAR_DEPTH) {
         wvr->shadow_depth_clear_pending = false;
      } else if (hw_clear_ok && (buffers & PIPE_CLEAR_DEPTH)) {
         wvr->shadow_depth_clear_pending = true;
         wvr->shadow_depth_clear_value = depth;
      }
      if (sw_buffers & PIPE_CLEAR_COLOR0) {
         wildcat_shadow_clear_forget(
            wvr, wvr->softpipe->framebuffer.nr_cbufs ?
                 wvr->softpipe->framebuffer.cbufs[0].texture : NULL);
      } else if (hw_clear_ok && (buffers & PIPE_CLEAR_COLOR0)) {
         wildcat_shadow_clear_defer(
            pipe, wvr, wvr->softpipe->framebuffer.cbufs[0].texture, color,
            color_clear_mask);
      }
      if (!hw_clear_ok) {
         if (sw_buffers & PIPE_CLEAR_COLOR0)
            wildcat_vbuf_mark_software_color(
               wvr, wvr->softpipe->framebuffer.cbufs[0].texture);
         if (sw_buffers & PIPE_CLEAR_DEPTH)
            wildcat_vbuf_mark_software_depth(
               wvr, wvr->softpipe->framebuffer.zsbuf.texture);
         if (sw_buffers & PIPE_CLEAR_STENCIL)
            wildcat_vbuf_mark_software_stencil(
               wvr, wvr->softpipe->framebuffer.zsbuf.texture);
         return;
      }
   }

   if (buffers & PIPE_CLEAR_COLOR0) {
      /* ABI 1.20 canonical ARGB8888; X8 targets force alpha to one. */
      argb =
         ((uint32_t)(alpha_buffer ?
            CLAMP(color->f[3], 0.0f, 1.0f) * 255.0f + 0.5f : 255.0f) << 24) |
         ((uint32_t)(CLAMP(color->f[0], 0.0f, 1.0f) * 255.0f + 0.5f) << 16) |
         ((uint32_t)(CLAMP(color->f[1], 0.0f, 1.0f) * 255.0f + 0.5f) << 8) |
         (uint32_t)(CLAMP(color->f[2], 0.0f, 1.0f) * 255.0f + 0.5f);
      if (wvr->cs.dest_alpha_supported)
         color_mask = wildcat_vbuf_clear_write_mask(color_clear_mask,
                                                     alpha_buffer);
      clear_buffers |= DRM_WILDCAT_CLEAR_COLOR;
   }
   if (buffers & PIPE_CLEAR_DEPTH) {
      double clamped = CLAMP(depth, 0.0, 1.0);
      uint32_t native;

      /* The viewport writes float32 ZScale/ZCenter derived from 0xffffff00.
       * Its z=0.75 fragment is 0xbfffff00, whereas an exact double-precision
       * clear would be 0xbfffff40 and fail EQUAL.  Quantize the native clear
       * to float32, then invert the kernel's UNORM32 -> 0xffffff00 mapping.
       * The integer round trip preserves the quantized native word exactly. */
      native = (uint32_t)(float)(clamped * 4294967040.0);
      depth_unorm = (uint32_t)(((uint64_t)native * UINT32_MAX +
                                0x7fffff80ULL) / 0xffffff00ULL);
      clear_buffers |= DRM_WILDCAT_CLEAR_DEPTH;
   }
   if (buffers & PIPE_CLEAR_STENCIL)
      clear_buffers |= DRM_WILDCAT_CLEAR_STENCIL;
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: clear %ux%u buffers %#x color %08x mask %08x "
                "depth %08x stencil %02x/%02x alpha %u\n",
                target_width, target_height,
                clear_buffers, argb, color_mask, depth_unorm,
                stencil & 0xff, stencil_clear_mask & 0xff, alpha_buffer);
   /* Finish and invalidate softpipe's packed-ZS tiles before the hardware
    * changes either plane.  Otherwise a tile cached before this clear can later
    * bypass the freshly read-back backing store, and a lazy clear flag can be
    * materialized after native ownership was established. */
   if ((clear_buffers & (DRM_WILDCAT_CLEAR_DEPTH |
                         DRM_WILDCAT_CLEAR_STENCIL)) &&
       wvr->softpipe->zsbuf_cache)
      sp_flush_tile_cache(wvr->softpipe->zsbuf_cache);
   {
      int ret = wildcat_cs_clear(&wvr->cs, clear_buffers, argb, depth_unorm,
                                 color_mask, alpha_buffer, stencil,
                                 stencil_clear_mask);

      if (clear_buffers & DRM_WILDCAT_CLEAR_COLOR) {
         if (!ret) {
            wildcat_vbuf_mark_native_color(wvr);
         } else {
            /* The deferral above assumed this would succeed.  It did not, so
             * software owns the buffer and the clear it skipped must happen
             * now -- exactly the depth path's recovery below. */
            wildcat_vbuf_materialize_shadow_color(pipe, wvr);
            wildcat_vbuf_mark_software_color(
               wvr, wvr->softpipe->framebuffer.cbufs[0].texture);
         }
      }
      if (clear_buffers & DRM_WILDCAT_CLEAR_STENCIL) {
         if (!ret)
            wildcat_vbuf_mark_native_stencil(wvr);
         else {
            /* The software clear was deliberately omitted above.  The ioctl
             * did not establish hardware authority, so execute that exact
             * stencil clear now and keep the plane software-owned. */
            wvr->fallback_clear(pipe, PIPE_CLEAR_STENCIL, 0,
                                stencil_clear_mask, scissor_state, color,
                                depth, stencil);
            wildcat_vbuf_mark_software_stencil(
               wvr, wvr->softpipe->framebuffer.zsbuf.texture);
         }
      }
      if (clear_buffers & DRM_WILDCAT_CLEAR_DEPTH) {
         if (!ret) {
            wildcat_vbuf_mark_native_depth(wvr);
         } else {
            wildcat_vbuf_materialize_shadow_depth(pipe, wvr);
            wildcat_vbuf_mark_software_depth(
               wvr, wvr->softpipe->framebuffer.zsbuf.texture);
         }
      }
   }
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
 * Filling that resource from the render target on a read map is the fix, and it
 * is exact for any framebuffer the backend placed 1:1 -- the whole scanout, or
 * the sub-rectangle a smaller framebuffer occupies (struct wildcat_vbuf_map).
 * Only a STRETCHED framebuffer (WILDCAT_NATIVE=2 on a framebuffer that is not
 * the scanout) has no pixel-for-pixel correspondence to recover, and that case
 * is still left to the software copy rather than answered approximately.
 */
/*
 * Would a read map of this resource be filled from the render target, and if so
 * with what geometry and byte layout?
 *
 * Split out from the fill because the answer has to be known BEFORE the
 * mapping is created: _mesa_map_renderbuffer() asks for PIPE_MAP_READ only
 * (renderbuffer.c:486 -> pipe_texture_map(..., access=1)), and for a window the
 * winsys honours that literally with a read-only mapping.  Writing the hardware
 * content into it then faults.  So wildcat_texture_map() consults this first and
 * adds PIPE_MAP_WRITE for exactly the mappings it is going to fill.
 *
 * This never triggered before the host-order ARGB formats were added below:
 * every window and FBO on this big-endian host is A8R8G8B8 or X8R8G8B8, the
 * format switch rejected both, and so this path had never once written a byte
 * on SPARC64.
 */
static bool
wildcat_readback_plan(struct wildcat_vbuf_render *wvr,
                      struct pipe_resource *resource, unsigned level,
                      const struct pipe_box *box,
                      struct wildcat_vbuf_map *map, unsigned off[4],
                      bool *fmt_has_alpha, bool *front)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   unsigned r_off, g_off, b_off, a_off;

   *front = false;

   if (!wvr->cs.readback_supported || level || !box)
      return false;
   if (!fb->nr_cbufs || !fb->cbufs[0].texture)
      return false;
   if (resource == wildcat_front_read_resource &&
       resource != fb->cbufs[0].texture &&
       wvr->cs.front_readback_supported && wvr->cs.double_buffered &&
       !wvr->cs.offscreen_target && !wvr->cs.hidden_draw &&
       (resource->bind & (PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET)) &&
       resource->width0 == fb->width && resource->height0 == fb->height &&
       wvr->native_color == fb->cbufs[0].texture)
      *front = true;
   if (fb->cbufs[0].texture != resource || wvr->native_color != resource) {
      /*
       * ONLY the bound colour buffer reads the glass; an UNBOUND sibling
       * attachment reads its own shadow, which checkpoint-on-switch
       * (wildcat_set_framebuffer_state) and the swap-time sibling freshen
       * (wildcat_flush_resource) keep equal to that buffer's LOGICAL
       * content.  A first version handed every same-size sibling the glass
       * and made glDrawBuffer(GL_FRONT) "modify" the back buffer --
       * drawbuffer-modes, front-invalidate-back and swapbuffers-behavior
       * all failed on it.  The ONE exception is the freshen override: the
       * freshen exists to load a sibling FROM the glass, so its own map is
       * served, under the sibling safety conditions.
       */
      if (!*front && (resource != wvr->freshen_target ||
          !(resource->bind &
            (PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET)) ||
          wvr->cs.double_buffered ||
          resource == wvr->software_color))
         return false;
   }
   if (wildcat_vbuf_map_compute(wvr, map) != WC_MAP_OK)
      return false;
   if (!map->sub_rect) {
      if (!wvr->warned_readback) {
         wvr->warned_readback = true;
         mesa_logw("wildcat: not reading back a %ux%u framebuffer; it was "
                   "stretched onto the %ux%u target, so the mapping is not "
                   "pixel-exact -- glReadPixels returns software content\n",
                   map->fb_width, map->fb_height,
                   map->target_width, map->target_height);
      }
      return false;
   }
   if (box->x + box->width > map->fb_width ||
       box->y + box->height > map->fb_height)
      return false;

   /*
    * The ioctl speaks canonical XRGB8888 words; the resource wants its own
    * channel bytes.  A pipe_format names its channels in memory order from the
    * lowest address, so each one is just a set of byte offsets within the
    * pixel.  Anything not listed here keeps the software content rather than
    * being filled with a guess.
    *
    * A8R8G8B8/X8R8G8B8 are the host-order ARGB pair, which is what a window or
    * an FBO actually gets on this big-endian host -- the DDX advertises
    * host-order BX24 visuals.  Before they were listed, glReadPixels on a
    * SPARC64 window fell back to software content for 152 of the 365 curated
    * tests: the hardware drew the frame and the readback then refused to look
    * at it.
    */
   switch (resource->format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
      r_off = 0; g_off = 1; b_off = 2; a_off = 3;
      break;
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
      b_off = 0; g_off = 1; r_off = 2; a_off = 3;
      break;
   case PIPE_FORMAT_A8R8G8B8_UNORM:
   case PIPE_FORMAT_X8R8G8B8_UNORM:
      a_off = 0; r_off = 1; g_off = 2; b_off = 3;
      break;
   default:
      /* fall through to the unsupported-format report */
      if (!wvr->warned_readback) {
         wvr->warned_readback = true;
         mesa_logw("wildcat: no readback for colour-buffer format %u\n",
                   resource->format);
      }
      return false;
   }

   off[0] = r_off;
   off[1] = g_off;
   off[2] = b_off;
   off[3] = a_off;
   /*
    * Only an alpha-bearing format gets the stored byte.  GL requires a
    * framebuffer without an alpha channel to read alpha as 1.0, so an X8 format
    * must not be handed whatever the hardware happens to have left there.
    */
   *fmt_has_alpha = util_format_has_alpha(resource->format);
   /*
    * The windowed alpha byte is a real GL alpha plane -- the fbconfigs here
    * carry alpha 8 and dozens of windowed tests read meaningful destination
    * alpha back (blend-func, texwrap, draw-pixels...), so it must be
    * reported raw.  A rule that forced 1.0 for windowed framebuffers was
    * tried and regressed 72 tests in one profile run.  The
    * one genuine casualty stays lost for now: a SINGLE-buffered client's
    * front flush makes X copy the drawable into the window, and X preserves
    * its shadow's fourth byte (zero) rather than the source's, so glass
    * alpha dies wherever that copy lands -- gl-1.0-polygon-line-aa reads
    * alpha after exactly such a flush and fails on it.  Fixing that means
    * an alpha-preserving DDX upload (RGB plane mask), not a lie here.
    */
   return true;
}

static bool
wildcat_depth_readback_plan(struct wildcat_vbuf_render *wvr,
                            struct pipe_resource *resource, unsigned level,
                            const struct pipe_box *box,
                            struct wildcat_vbuf_map *map, bool *read_depth,
                            bool *read_stencil)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   const struct util_format_description *desc;
   bool depth, stencil;

   *read_depth = false;
   *read_stencil = false;
   if (!box || fb->zsbuf.texture != resource)
      return false;
   /* The hardware target represents exactly this bound surface.  A different
    * mip or layer has no proved address correspondence to the display-owned
    * depth/stencil allocations, even when it shares the pipe_resource. */
   if (level != fb->zsbuf.level || level || fb->zsbuf.first_layer ||
       fb->zsbuf.last_layer || box->z != (int)fb->zsbuf.first_layer ||
       box->depth != 1 || fb->zsbuf.format != resource->format)
      return false;
   desc = util_format_description(resource->format);
   if (!desc)
      return false;
   depth = util_format_has_depth(desc) &&
           wvr->cs.depth_readback_supported &&
           wvr->native_depth == resource;
   stencil = util_format_has_stencil(desc) &&
             wvr->cs.stencil_readback_supported &&
             wvr->native_stencil == resource;
   /* Depth and stencil are independent authorities.  In particular, a
    * stencil-only clear must be readable without inventing depth ownership. */
   if (!depth && !stencil)
      return false;
   if (wildcat_vbuf_map_compute(wvr, map) != WC_MAP_OK)
      return false;
   if (!map->sub_rect) {
      if (!wvr->warned_depth_readback) {
         wvr->warned_depth_readback = true;
         mesa_logw("wildcat: not reading back stretched hardware ZS for "
                   "a %ux%u framebuffer on the %ux%u target\n",
                   map->fb_width, map->fb_height,
                   map->target_width, map->target_height);
      }
      return false;
   }
   if (box->x < 0 || box->y < 0 || box->width <= 0 || box->height <= 0 ||
       box->x + box->width > map->fb_width ||
       box->y + box->height > map->fb_height ||
       box->x + box->width > (int)u_minify(resource->width0, level) ||
       box->y + box->height > (int)u_minify(resource->height0, level))
      return false;
   *read_depth = depth;
   *read_stencil = stencil;
   return true;
}

/* Fill a mapping already known to be fillable, and writable (see the plan). */
static bool
wildcat_readback_fill(struct wildcat_vbuf_render *wvr,
                      const struct wildcat_vbuf_map *map,
                      const unsigned off[4], bool fmt_has_alpha, bool front,
                      const struct pipe_box *box,
                      struct pipe_transfer *transfer, void *ptr)
{
   const unsigned r_off = off[0], g_off = off[1];
   const unsigned b_off = off[2], a_off = off[3];
   const bool host_argb =
      r_off == 1 && g_off == 2 && b_off == 3 && a_off == 0;
   /* B,G,R,A in ascending bytes -- the XRGB8888/ARGB8888 layout every Wayland
    * window buffer uses -- is the canonical word stored little-endian. */
   const bool bgra_bytes =
      r_off == 2 && g_off == 1 && b_off == 0 && a_off == 3;
   const size_t texels = (size_t)box->width * box->height;
   uint8_t *rows = ptr;
   uint32_t *raw;
   unsigned i, src_top;

   if (wvr->readback_scratch_texels < texels) {
      uint32_t *grown = realloc(wvr->readback_scratch,
                                texels * sizeof(*grown));

      if (!grown)
         return false;
      wvr->readback_scratch = grown;
      wvr->readback_scratch_texels = texels;
   }
   raw = wvr->readback_scratch;
   /*
    * Drain our own rendering first.  wildcat_cs_readback() only FLUSHES the
    * command buffer -- it hands the words to the kernel and returns without
    * waiting for the render to retire -- and its contract says so explicitly:
    * "The caller must have drained its own rendering first
    * (wildcat_cs_finish)" (wildcat_cs.h:355).  The depth readback honours that;
    * this one did not, so glReadPixels could observe the target as it stood
    * before the last draw retired.
    *
    * This closes a real race, but be clear about what it does NOT fix: the
    * stale reads in gl-1.0-read-cache-stress-test, draw-sync,
    * draw-copypixels-sync and gl-1.1-read-pixels-after-display-list all survive
    * it unchanged.  Those have a separate cause below Mesa -- see
    * docs/15-testing-and-instruments.md section 15.9, and glnativereadpixels'
    * repeated-draw phase, which reproduces them with the readback ioctl taken
    * out of the loop entirely.
    *
    * The wait costs nothing that GL does not already require: glReadPixels is a
    * synchronisation point by definition.  Failing to drain leaves softpipe's
    * content in place, exactly as the readback-ioctl error path below does.
    */
   if (wildcat_cs_finish(&wvr->cs))
      return false;
   /* One userspace round trip for the rectangle.  The kernel already splits
    * it into bounded 32-row DMA chunks and returns top-first rows.  Issuing an
    * ioctl per row made an otherwise small FBO stage need hundreds of engine
    * setup/close chains. */
   src_top = wvr->last_flip_y ? box->y :
      map->fb_height - box->y - box->height;
   if (wildcat_cs_readback(&wvr->cs,
                           front ? DRM_WILDCAT_READBACK_FRONT : 0,
                           box->x, src_top,
                           box->width, box->height, raw, box->width * 4))
      return false;
   if (front)
      wildcat_drops.hw_front_reads++;
   for (i = 0; i < box->height; i++) {
      /* Whether resource row 0 is the target's first or last returned row
       * depends on the orientation used by the draw. */
      unsigned src_row = wvr->last_flip_y ? i : box->height - 1u - i;
      const uint32_t *line = raw + (size_t)src_row * box->width;
      uint8_t *dst = rows + (size_t)i * transfer->stride;
      unsigned x;

      /* The kernel returns canonical ARGB words.  For the host-order ARGB
       * window format those words already have the resource's byte layout;
       * see docs/12-buffers-and-presentation.md section 12.6.4. */
      if (host_argb) {
         memcpy(dst, line, (size_t)box->width * 4);
         if (!fmt_has_alpha)
            for (x = 0; x < box->width; x++)
               dst[x * 4] = 0xff;
         continue;
      }
      /* A word per texel for the window layout: the per-byte loop below was
       * the largest cost of staging a render-node frame (sparc64 traps a
       * misaligned word, so an unaligned row keeps it). */
      if (bgra_bytes && !((uintptr_t)dst & 3u)) {
         uint32_t *d32 = (uint32_t *)dst;
         /* Canonical alpha is the top byte; the store puts it at byte 3. */
         const uint32_t opaque = fmt_has_alpha ? 0 : 0xff000000u;

         for (x = 0; x < box->width; x++)
            wildcat_vbuf_store_le32(&d32[x], line[x] | opaque);
         continue;
      }
      for (x = 0; x < box->width; x++) {
         uint32_t p = line[x];

         dst[x * 4 + r_off] = (p >> 16) & 0xff;
         dst[x * 4 + g_off] = (p >> 8) & 0xff;
         dst[x * 4 + b_off] = p & 0xff;
         /* The ioctl's top byte is the framebuffer's alpha byte -- the same one
          * the vendor's alphaMask 0xff000000 names.  A format without an alpha
          * channel reads 1.0 instead, as GL requires. */
         dst[x * 4 + a_off] = fmt_has_alpha ? (p >> 24) & 0xff : 0xff;
      }
   }
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: read back %ux%u at %u,%u (%s), first pixel "
                "%02x%02x%02x%02x\n",
                box->width, box->height, box->x, box->y,
                wvr->last_flip_y ? "same-row" : "y-mirrored",
                rows[off[0]], rows[off[1]], rows[off[2]], rows[off[3]]);
   return true;
}

/*
 * Fill one mapped softpipe depth/stencil resource from the native display
 * target.
 *
 * ABI 1.34 adds the STENCIL half, and it is what makes hardware stencil
 * CORRECT rather than merely fast: the hardware planes and this shadow are two
 * copies of the same GL buffer, and every software consumer -- a diverted draw,
 * glReadPixels(GL_STENCIL_INDEX), a blit -- reads the shadow.  The plan snapshots
 * depth and stencil authority separately; this fill updates exactly the native
 * halves and preserves the software-owned half of a packed resource.
 */
static bool
wildcat_depth_readback_fill(struct wildcat_vbuf_render *wvr,
                            const struct wildcat_vbuf_map *map,
                            bool want_depth, bool want_stencil,
                            const struct pipe_box *box,
                            struct pipe_transfer *transfer, void *ptr)
{
   const enum pipe_format format = transfer->resource->format;
   uint32_t *raw;
   uint8_t *bytes = NULL;
   unsigned src_top;

   raw = malloc((size_t)box->width * box->height * sizeof(*raw));
   if (!raw)
      return false;
   if (want_stencil) {
      bytes = malloc((size_t)box->width * box->height);
      if (!bytes) {
         free(raw);
         return false;
      }
   }
   if (wildcat_cs_finish(&wvr->cs))
      goto fail;

   src_top = wvr->last_flip_y ? box->y :
      map->fb_height - box->y - box->height;
   if (want_depth &&
       wildcat_cs_readback(&wvr->cs, DRM_WILDCAT_READBACK_DEPTH,
                           box->x, src_top, box->width, box->height,
                           raw, box->width * sizeof(*raw)))
      goto fail;
   if (want_depth)
      for (unsigned i = 0; i < (unsigned)box->height; i++) {
         unsigned src_row = wvr->last_flip_y ? i : box->height - 1u - i;
         uint8_t *dst = (uint8_t *)ptr + (size_t)i * transfer->stride;

         util_format_pack_z_32unorm(format, dst,
                                    raw + (size_t)src_row * box->width,
                                    box->width);
      }
   if (want_stencil) {
      /*
       * Same operation, same row flip, one word different in the read frame:
       * the command is 0x44001002 against depth's 0x43001002.  It returns one
       * u32 per sample holding the 8-bit value, so narrow it for the packer.
       */
      if (wildcat_cs_readback(&wvr->cs, DRM_WILDCAT_READBACK_STENCIL,
                              box->x, src_top, box->width, box->height,
                              raw, box->width * sizeof(*raw)))
         goto fail;
      for (unsigned i = 0; i < (unsigned)box->height; i++) {
         unsigned src_row = wvr->last_flip_y ? i : box->height - 1u - i;
         const uint32_t *line = raw + (size_t)src_row * box->width;
         uint8_t *dst = (uint8_t *)ptr + (size_t)i * transfer->stride;

         for (unsigned x = 0; x < (unsigned)box->width; x++)
            bytes[x] = line[x] & 0xff;
         /* util_format_z24_unorm_s8_uint_pack_s_8uint() converts the existing
          * word from little endian but stores the result as a native word.  On
          * this big-endian host that puts stencil in byte 3 while the matching
          * unpacker reads native bits 31:24 (byte 0): hardware returned 0x00,
          * the immediate map was ff ff ff 00, and glReadPixels saw 0xff.
          * Preserve depth and replace the native stencil field directly for
          * this format, exactly as pack_separate() does. */
         if (format == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
            uint32_t *words = (uint32_t *)dst;

            for (unsigned x = 0; x < (unsigned)box->width; x++)
               words[x] = (words[x] & 0x00ffffffu) |
                          ((uint32_t)bytes[x] << 24);
         } else {
            util_format_pack_s_8uint(format, dst, bytes, box->width);
         }
         if (!i && wildcat_trace_enabled()) {
            uint8_t packed = 0;

            util_format_unpack_s_8uint(format, &packed, dst, 1);
            mesa_logw("wildcat: stencil readback raw %02x packed %02x "
                      "format %u\n", bytes[0], packed, format);
         }
      }
   }
   free(bytes);
   free(raw);
   /* A partial read does not materialize the rest of a deferred depth clear.
    * Keep the deferral until a full sync or an external write-map (which forces
    * that full sync before ownership changes in wildcat_texture_map()). */
   if (want_depth && box->x == 0 && box->y == 0 &&
       box->width >= (int)map->fb_width &&
       box->height >= (int)map->fb_height)
      wvr->shadow_depth_clear_pending = false;
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: read back hardware %s%s%ux%u at %u,%u (%s)\n",
                want_depth ? "depth" : "",
                want_stencil ? (want_depth ? "+stencil " : "stencil ") : " ",
                box->width, box->height, box->x, box->y,
                wvr->last_flip_y ? "same-row" : "y-mirrored");
   return true;

fail:
   free(bytes);
   free(raw);
   return false;
}

static void *
wildcat_texture_map(struct pipe_context *pipe, struct pipe_resource *resource,
                    unsigned level, unsigned usage, const struct pipe_box *box,
                    struct pipe_transfer **out_transfer)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);
   struct wildcat_vbuf_map map;
   unsigned off[4] = {0};
   bool fill, fill_depth, read_depth = false, read_stencil = false;
   bool requested_write, fmt_has_alpha = false, front = false;
   void *ptr;

   if (!wvr)
      return NULL;

   /*
    * Decide before mapping, and ask for write access when the answer is yes:
    * _mesa_map_renderbuffer() requests PIPE_MAP_READ alone, and for a window
    * the winsys gives back a genuinely read-only mapping, so filling it from
    * the render target would fault.  Upgrading only the mappings that get
    * filled leaves every other transfer exactly as softpipe had it.
    */
   /* ABI 1.97: texels the engine copied in are read back first. */
   if (level == 0 && !wildcat_vbuf_tex_settle_resource(wvr, resource))
      return NULL;
   requested_write = usage & PIPE_MAP_WRITE;
   if (requested_write)
      wildcat_vbuf_tex_note_write(wvr, resource, level, box);
   /* A caller that can write a packed ZS mapping may preserve either plane and
    * alter the other.  Before that untyped write transfers authority to
    * software, refresh the WHOLE supported surface so pixels outside a partial
    * box do not remain stale.  The recursive map is READ-only, so it does not
    * re-enter this arm.  Softpipe raster/blit fallbacks do their equivalent
    * full sync explicitly before setting software_render. */
   if (requested_write && !wvr->software_render &&
       !wvr->binding_framebuffer &&
       util_format_is_depth_or_stencil(resource->format) &&
       (wvr->native_depth == resource || wvr->native_stencil == resource))
      wildcat_vbuf_sync_native_zs(pipe, wvr);
   fill_depth = !wvr->software_render && (usage & PIPE_MAP_READ) &&
                wildcat_depth_readback_plan(wvr, resource, level, box, &map,
                                            &read_depth, &read_stencil);
   fill = fill_depth ||
          (!wvr->software_render && (usage & PIPE_MAP_READ) &&
           wildcat_readback_plan(wvr, resource, level, box, &map, off,
                                 &fmt_has_alpha, &front));
   if (fill)
      usage |= PIPE_MAP_WRITE;

   /*
    * A read that will NOT be filled from the hardware returns softpipe's own
    * pixels, so a deferred clear must be materialised first.
    *
    * A read that WILL be filled may still need it: the fill only writes `box`,
    * so dropping the deferral is safe only when the box covers the whole level.
    * A PARTIAL fill that forgets the clear leaves every pixel outside the box
    * holding whatever the shadow held before -- zeros, for a fresh resource.
    * That stays invisible for as long as the resource remains hardware-owned,
    * because later reads are filled too; it becomes visible the moment
    * ownership flips to software, and then the untouched region reads BLACK.
    * gl-1.0-scissor-copypixels is that shape exactly: softpipe's CPU blit into
    * the framebuffer takes ownership, and every probe outside the 10x10 the
    * blit source read had filled came back black.
    *
    * So materialise first and let the box overwrite it.  Correct either way,
    * and it costs a full-resource CPU fill only for a partial read of a
    * resource that still has a native clear pending.
    *
    * This is also where a deferral aimed at a buffer that is no longer bound
    * gets run, which is the whole reason the deferral is per resource: a
    * double-buffered client clears the buffer it is about to leave, swaps, and
    * then reads it.
    */
   /*
    * ...but NOT for softpipe's own tile-cache rebind.
    *
    * softpipe_set_framebuffer_state() re-maps every surface through
    * sp_tile_cache_set_surface() with PIPE_MAP_READ_WRITE, and that map is
    * bookkeeping: nobody is reading pixels, softpipe is attaching its cache.
    * Materialising a deferred clear there costs a full-surface CPU fill on
    * every framebuffer bind, which for a double-buffered client is every single
    * SwapBuffers -- perf put `util_fill_rect` at 24.65% of the whole native
    * frame, reached from glClear through wildcat_shadow_clear_fill_offscreen,
    * the largest userspace cost in the profile.
    *
    * The deferral is per resource and survives the rebind by design, so
    * skipping it here does not lose it: it is still run by whatever first
    * genuinely reads that resource, which is the invariant the per-resource
    * deferral was introduced for.  `binding_framebuffer` already exists to tell
    * these maps apart -- the ownership rules below ignore them for the same
    * reason.
    */
   if ((usage & PIPE_MAP_READ) && !wvr->software_render &&
       !wvr->binding_framebuffer &&
       wildcat_shadow_clear_find(wvr, resource)) {
      bool covers_level =
         box->x == 0 && box->y == 0 && box->z == 0 &&
         box->width >= (int)u_minify(resource->width0, level) &&
         box->height >= (int)u_minify(resource->height0, level) &&
         box->depth >= (int)u_minify(resource->depth0, level);

      if (fill && covers_level)
         wildcat_shadow_clear_forget(wvr, resource);
      else
         wildcat_vbuf_materialize_shadow_color_res(pipe, wvr, resource);
   }

   ptr = wvr->fallback_texture_map(pipe, resource, level, usage, box,
                                   out_transfer);
   if (ptr && fill_depth) {
      if (!wildcat_depth_readback_fill(wvr, &map, read_depth, read_stencil,
                                       box, *out_transfer, ptr)) {
         pipe->texture_unmap(pipe, *out_transfer);
         *out_transfer = NULL;
         ptr = NULL;
      }
   } else if (ptr && fill &&
              !wildcat_readback_fill(wvr, &map, off, fmt_has_alpha, front, box,
                                     *out_transfer, ptr)) {
      pipe->texture_unmap(pipe, *out_transfer);
      *out_transfer = NULL;
      ptr = NULL;
   }
   if (ptr && requested_write && !wvr->binding_framebuffer) {
      wildcat_vbuf_invalidate_native_color(wvr, resource);
      if (util_format_is_depth_or_stencil(resource->format))
         wildcat_vbuf_mark_software_zs(wvr, resource);
   }
   return ptr;
}

/*
 * softpipe_set_framebuffer_state() re-maps every bound surface through
 * sp_tile_cache_set_surface(), with PIPE_MAP_READ_WRITE.  Those maps arrive at
 * wildcat_texture_map() indistinguishable from a client mapping the buffer to
 * write it, so bracket the call and let the ownership rules ignore them.
 */
/*
 * ABI 1.33: keep a copy of the polygon stipple, then pass it on.
 *
 * The pass-through is not optional: it reaches the draw module's own pstipple
 * stage, which is what softpipe uses on every divert, and it is also what keeps
 * that stage's stipple texture current for the divert that has not happened
 * yet.  The stored form is Gallium's -- 32 rows, bit 31 the leftmost pixel, row
 * 0 the TOP row of the window (st_update_polygon_stipple already inverted GL's
 * bottom-origin pattern for us) -- and wildcat_cs_set_polygon_stipple does the
 * conversion to the wire word.
 */
static void
wildcat_set_polygon_stipple(struct pipe_context *pipe,
                            const struct pipe_poly_stipple *stipple)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);

   if (wvr && stipple)
      memcpy(wvr->poly_stipple, stipple->stipple, sizeof(wvr->poly_stipple));
   if (wvr && wvr->fallback_set_polygon_stipple)
      wvr->fallback_set_polygon_stipple(pipe, stipple);
}

static void
wildcat_set_sample_coverage(struct pipe_context *pipe, bool enabled,
                            float value, bool invert)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);

   if (wvr) {
      wvr->sample_coverage_enabled = enabled;
      wvr->sample_coverage_value = value;
      wvr->sample_coverage_invert = invert;
      if (wvr->fallback_set_sample_coverage)
         wvr->fallback_set_sample_coverage(pipe, enabled, value, invert);
   }
}

static void (*wildcat_fallback_set_framebuffer_state)(
   struct pipe_context *pipe, const struct pipe_framebuffer_state *fb);

/*
 * Materialise the complete colour attachment while its explicit target is
 * still selected.  The map goes through wildcat_texture_map(), which performs
 * FINISH followed by the ordered engine readback and format conversion.  Once
 * it succeeds the ordinary Gallium resource is authoritative, so sampling it
 * takes the already-proved texture upload path rather than guessing that the
 * framebuffer tile layout is sampler-compatible.
 */
static bool
wildcat_vbuf_stage_offscreen_color(struct pipe_context *pipe,
                                   struct wildcat_vbuf_render *wvr)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   const struct pipe_surface *cbuf;
   struct pipe_resource *resource;
   struct pipe_transfer *transfer = NULL;
   struct pipe_box box;
   void *ptr;

   if (!wildcat_vbuf_fb_is_offscreen(wvr, fb) || !wvr->cs.offscreen_target)
      return true;
   cbuf = &fb->cbufs[0];
   resource = cbuf->texture;
   if (wvr->native_color != resource)
      return true;

   box.x = 0;
   box.y = 0;
   box.z = cbuf->first_layer;
   box.width = fb->width;
   box.height = fb->height;
   box.depth = 1;
   ptr = pipe->texture_map(pipe, resource, cbuf->level, PIPE_MAP_READ,
                           &box, &transfer);
   if (!ptr) {
      mesa_logw("wildcat: failed to stage %ux%u offscreen colour target; "
                "keeping subsequent work in softpipe\n",
                fb->width, fb->height);
      return false;
   }
   pipe->texture_unmap(pipe, transfer);
   wildcat_shadow_clear_forget(wvr, resource);
   wildcat_vbuf_tex_invalidate_resource(wvr, resource);
   wildcat_vbuf_mark_software_color(wvr, resource);
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: staged %ux%u offscreen target for sampling\n",
                fb->width, fb->height);
   return true;
}

/*
 * A frame whose truth is the buffer's memory -- drawn in software, or the
 * engine copy failed -- goes into the snapshot through the CPU: bottom row
 * first, the orientation the engine copy writes (the consumer's TEXCOPY
 * fallback flips a staged buffer the same way).
 */
static bool
wildcat_vbuf_snapshot_upload(struct pipe_context *pipe,
                             struct wildcat_vbuf_render *wvr,
                             struct pipe_resource *res,
                             const struct wildcat_snapshot_slot *slot)
{
   const unsigned w = MIN2(res->width0, slot->width);
   const unsigned h = MIN2(res->height0, slot->height);
   struct pipe_sampler_view view;
   struct pipe_transfer *transfer = NULL;
   struct pipe_box box;
   const uint8_t *src;
   uint8_t *rgba;
   bool ok;

   memset(&view, 0, sizeof(view));
   view.format = res->format;
   view.swizzle_r = PIPE_SWIZZLE_X;
   view.swizzle_g = PIPE_SWIZZLE_Y;
   view.swizzle_b = PIPE_SWIZZLE_Z;
   view.swizzle_a = PIPE_SWIZZLE_W;
   rgba = calloc((size_t)slot->width * slot->height, 4u);
   if (!rgba)
      return false;
   u_box_2d(0, 0, (int)w, (int)h, &box);
   src = pipe->texture_map(pipe, res, 0, PIPE_MAP_READ, &box, &transfer);
   if (!src) {
      free(rgba);
      return false;
   }
   ok = wildcat_vbuf_unpack_plane(&view, src, transfer->stride, w, h,
                                  slot->width, slot->height, false, false,
                                  true, WILDCAT_TEX_MODE_RGBA, rgba);
   pipe->texture_unmap(pipe, transfer);
   ok = ok && !wildcat_cs_tex_upload(&wvr->cs, WC3C_TEX_TARGET_2D,
                                     slot->address, slot->width,
                                     slot->height, 1u,
                                     DRM_WILDCAT_TEX_FORMAT_RGBA8, rgba);
   free(rgba);
   return ok;
}

/*
 * ABI 1.66, producer side: put the frame about to be presented into its
 * buffer's snapshot, so a compositor samples it in place rather than mapping
 * the buffer.  Returns true when the caller must NOT stage: either a consumer
 * samples the snapshot, so nobody reads the buffer's memory, or the staging
 * was done here already.  false leaves presentation as it was.
 *
 * The buffer's memory is still staged until a consumer has BOUND the
 * snapshot, so one that maps buffers instead is never shown missing pixels.
 */
static bool
wildcat_vbuf_present_snapshot(struct pipe_context *pipe,
                              struct wildcat_vbuf_render *wvr, bool discard)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   struct wildcat_snapshot_slot slot;
   struct pipe_resource *res;
   uint32_t gem, grants = 0;
   bool native, staged;

   if (!wvr->cs.snapshot_supported ||
       (!wvr->cs.render_node && !wvr->cs.x11_client) ||
       wvr->cs.target_copied || fb->nr_cbufs != 1)
      return false;
   res = fb->cbufs[0].texture;
   if (wvr->cs.x11_client && wvr->cs.double_buffered &&
       wvr->cs.msaa_active && res && wvr->native_color == res)
      return true; /* The resolve blit associates the shared single-sample BO. */
   if (!res || !softpipe_resource(res)->dt || res->target != PIPE_TEXTURE_2D ||
       fb->cbufs[0].level || fb->cbufs[0].first_layer)
      return false;
   gem = wildcat_vbuf_resource_gem_handle(wvr, res);
   if (!gem)
      return false;
   /* The engine copy is this buffer's frame only while the hardware target
    * is its truth -- the same test the staging makes. */
   native = (wvr->cs.offscreen_target || wvr->cs.hidden_draw ||
             wvr->cs.double_buffered) && wvr->native_color == res;
   if (!wildcat_cs_snapshot_get(&wvr->cs, res, gem, fb->width, fb->height,
                                native, &slot))
      return false;

   if (native) {
      /* An exclusive X client presents the IMAGE itself. The association
       * still identifies the producer to the DDX, without copying its frame. */
      if (wvr->cs.x11_client && wvr->cs.double_buffered)
         return true;
      if (!wildcat_cs_snapshot_copy(&wvr->cs, gem, fb->width, fb->height,
                                    &grants)) {
         wildcat_drops.snapshot_copies++;
         if (!grants)
            return false;
         /*
          * The snapshot is the presented frame, so skip the readback -- the
          * whole point.  The buffer's memory is then not this frame, which is
          * what EGL says of a buffer after a swap; and the target is about to
          * be the next buffer's, so it is not this one's truth either.  Drop
          * both claims rather than let a later read believe either.
          */
         if (discard) {
            wildcat_shadow_clear_forget(wvr, res);
            wildcat_vbuf_invalidate_native_color(wvr, res);
         }
         wildcat_drops.snapshot_unstaged++;
         return true;
      }
      if (wildcat_trace_enabled())
         mesa_logw("wildcat: SNAPSHOT/COPY gem %u failed: %s\n", gem,
                   strerror(errno));
   }

   /* The buffer's memory is the truth: make it so, then hand it over. */
   staged = !wvr->cs.offscreen_target ||
            wildcat_vbuf_stage_offscreen_color(pipe, wvr);
   if (staged && wildcat_vbuf_snapshot_upload(pipe, wvr, res, &slot)) {
      wildcat_drops.snapshot_uploads++;
   } else {
      /* Nothing correct can go in: have the consumer sample the buffer the
       * way it did before snapshots. */
      (void)wildcat_cs_snapshot_invalidate(&wvr->cs, gem);
      wildcat_drops.snapshot_invalidations++;
   }
   return true;
}

static void wildcat_vbuf_freshen_resource(struct pipe_context *pipe,
                                          struct wildcat_vbuf_render *wvr,
                                          struct pipe_resource *resource,
                                          unsigned level, unsigned layer);

static void
wildcat_vbuf_invalidate_mismatched_scanout(
   struct wildcat_vbuf_render *wvr,
   const struct pipe_framebuffer_state *fb)
{
   if (fb && (fb->width != wvr->screen->scanout_width ||
              fb->height != wvr->screen->scanout_height))
      wildcat_screen_invalidate_scanout(wvr->screen);
}

static void
wildcat_set_framebuffer_state(struct pipe_context *pipe,
                              const struct pipe_framebuffer_state *fb)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);
   const struct pipe_framebuffer_state *old_fb;
   struct pipe_resource *old_color = NULL, *new_color = NULL;
   bool old_offscreen, new_offscreen, eligible, keep_native, staged = true;
   bool new_msaa;
   unsigned new_msaa_samples;
   bool target_bound = false;
   bool adopt_window;

   /*
    * The call must always go through: dropping a framebuffer bind would leave
    * softpipe rendering to the previous surfaces.  wildcat_vbuf_from_pipe()
    * returns NULL whenever draw->render is not ours, so the saved hook is kept
    * file-static as well.  That is safe precisely because it is softpipe's own
    * set_framebuffer_state -- the same function pointer for every softpipe
    * context -- so any context's copy is the right one to call.
    */
   if (!wvr) {
      wildcat_fallback_set_framebuffer_state(pipe, fb);
      return;
   }

   old_fb = &wvr->softpipe->framebuffer;
   wildcat_cs_x11_update(&wvr->cs);
   wvr->x11_policy_valid = false;
   if (fb && fb->nr_cbufs && fb->cbufs[0].texture &&
       (fb->cbufs[0].texture->bind &
        (PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET)) &&
       (fb->width != wvr->scanout_fb_width ||
        fb->height != wvr->scanout_fb_height)) {
      wvr->scanout_fb_width = fb->width;
      wvr->scanout_fb_height = fb->height;
      wvr->scanout_recheck_before_render = true;
      wvr->scanout_transition_pending = true;
   }
   /*
    * CHECKPOINT-ON-SWITCH (the C4/C5 final form).  One physical glass
    * serves both window-system attachments of a windowed drawable, so the
    * moment the bound draw buffer changes, the outgoing buffer's logical
    * content exists ONLY on the glass -- and the incoming buffer is about
    * to draw over it.  Freshen the outgoing resource first: its shadow
    * then holds exactly what GL says that buffer contains, and reads of an
    * UNBOUND buffer -- which take the shadow, never the glass -- stay
    * correct.  gl-1.0-drawbuffer-modes is the witness: draw FRONT, then
    * read BACK; the back must show its own earlier content, not the
    * front's drawing (a read plan that handed every sibling the glass
    * regressed exactly that).  Cost: one small readback per
    * draw-buffer switch, which real workloads do rarely.
    */
   if (wvr->native_color && fb && fb->nr_cbufs &&
       fb->cbufs[0].texture != wvr->native_color &&
       !wvr->software_render &&
       (wvr->native_color->bind &
        (PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET))) {
      unsigned ck_w, ck_h;

      if (wildcat_screen_scanout(wvr->screen, &ck_w, &ck_h) &&
          (wvr->native_color->width0 != ck_w ||
           wvr->native_color->height0 != ck_h))
         wildcat_vbuf_freshen_resource(pipe, wvr, wvr->native_color, 0, 0);
   }
   /* Native-MS eligibility compares against the live scanout, so invalidate a
    * mismatched cached mode before that comparison rather than afterwards. */
   wildcat_vbuf_invalidate_mismatched_scanout(wvr, fb);
   new_msaa = wildcat_vbuf_native_msaa_eligible(wvr, fb);
   new_msaa_samples = new_msaa ? fb->cbufs[0].texture->nr_samples : 0;
   old_offscreen = wildcat_native_mode() == WILDCAT_NATIVE_ON &&
                   wildcat_vbuf_fb_is_offscreen(wvr, old_fb);
   new_offscreen = wildcat_native_mode() == WILDCAT_NATIVE_ON &&
                   wildcat_vbuf_fb_is_offscreen(wvr, fb);
   eligible = wildcat_vbuf_offscreen_eligible(wvr, fb);
   if (old_offscreen)
      old_color = old_fb->cbufs[0].texture;
   if (new_offscreen)
      new_color = fb->cbufs[0].texture;
   keep_native = old_offscreen && new_offscreen && old_color == new_color &&
                 eligible && wvr->cs.offscreen_target &&
                 wvr->cs.target_width == fb->width &&
                 wvr->cs.target_height == fb->height;

   /* The hardware accumulation store has no drawable identity.  A bind may
    * move the target or change its placement, so only CLEAR/LOAD in the new
    * binding may establish a fresh mirror. */
   wildcat_accum_invalidate(wvr);

   /*
    * Every batched draw was built for the framebuffer that is bound NOW -- its
    * viewport, its scissor and its target extent.  Get it to the engine before
    * the target moves out from under it.
    */
   (void)wildcat_cs_flush(&wvr->cs);

   if (wvr->cs.msaa_active &&
       wvr->cs.msaa_samples != new_msaa_samples)
      (void)wildcat_cs_set_msaa(&wvr->cs, 0);

   /*
    * `wvr->cs.offscreen_target` is the third condition, and it is the one that
    * cost a debugging session: staging READS the hardware target, so when there
    * is no longer a target bound there is nothing to read.  The kernel drops
    * every binding on a modeset, and the readback then failed, `staged` went
    * false, the bind below was skipped -- and the client stayed in softpipe for
    * the rest of its life because nothing ever re-bound.  A lost target is
    * precisely the case where the old contents are gone and staging is
    * meaningless.
    */
   if (old_offscreen && !keep_native && wvr->cs.offscreen_target) {
      /*
       * Staging reads the whole colour attachment back into the shared buffer
       * so a CPU consumer sees a persistent snapshot.  ABI 1.64 lets us omit
       * that expensive readback only while a scanout lease keeps the hardware
       * frame independently persistent.  An opportunistic windowed TEXCOPY is
       * not enough: the producer may begin the next frame before the compositor
       * samples the committed buffer, in which case TEXCOPY returns EBUSY and
       * the compositor consumes this staged snapshot.
       */
      if (wildcat_trace_enabled())
         mesa_logw("wildcat: staging decision: target_copied %u -> %s\n",
                   wvr->cs.target_copied,
                   wvr->cs.target_copied ? "SKIP" : "stage");
      staged = wvr->cs.target_copied ?
         true : wildcat_vbuf_stage_offscreen_color(pipe, wvr);
   }

   if (eligible && staged) {
      target_bound = wildcat_cs_set_target(&wvr->cs, true,
                                            fb->width, fb->height) == 0;
      /*
       * Name the target with the object a consumer will import, so a compositor
       * can have the engine copy out of it rather than map these pixels and
       * upload them again. Costs one ioctl per framebuffer bind and nothing if
       * the buffer is never shared.
       */
      if (target_bound && wvr->cs.texcopy_supported && fb->nr_cbufs) {
         const uint32_t named =
            wildcat_vbuf_resource_gem_handle(wvr, fb->cbufs[0].texture);

         if (wildcat_trace_enabled())
            mesa_logw("wildcat: naming the target with gem %u (bind %#x), "
                      "copies so far %u\n", named,
                      fb->cbufs[0].texture->bind, wvr->cs.target_copied);
         if (named &&
             wildcat_cs_render_target_attach_gem(&wvr->cs, named) &&
             wildcat_trace_enabled())
            mesa_logw("wildcat: ATTACH_GEM failed: %s\n", strerror(errno));
      }
   } else {
      (void)wildcat_cs_set_target(&wvr->cs, false, 0, 0);
      target_bound = false;
      /*
       * ABI 1.55: a WINDOWED window-system drawable draws its band into
       * the hidden image from its very first draw, so the desktop never
       * shows the ghost copy at (0,0).  Asked at bind, not at end of
       * frame: the first frame is the one a screenshot catches.  The
       * fullscreen (scanout-sized) case keeps its own end-of-frame
       * exclusive request, and an FBO bind above releases everything
       * through wildcat_cs_set_target(offscreen).
       */
      if (wildcat_vbuf_fb_is_windowed_display(wvr, fb)) {
         /* A fullscreen owner that shrank its drawable must relinquish
          * exclusive presentation before it may claim the shared hidden
          * image.  A failed release leaves hidden_draw false, and the
          * software gate below keeps the new window safe. */
         if (wvr->cs.double_buffered)
            (void)wildcat_cs_set_double_buffer(&wvr->cs, false);
         (void)wildcat_cs_set_hidden_draw(&wvr->cs, true);
      } else if (wvr->cs.hidden_draw) {
         /* The file stays open after a drawable changes size or a context
          * changes target; release its table slot at that transition. */
         (void)wildcat_cs_set_hidden_draw(&wvr->cs, false);
      }
   }

   /* Unlike ordinary windows, the resolver must target a hidden image from
    * the first draw.  Acquire double buffering and the native store before
    * exposing the private four-sample attachment to the state tracker. */
   if (new_msaa && !wvr->cs.msaa_active) {
      if (!wildcat_cs_set_double_buffer(&wvr->cs, true) &&
          !wildcat_cs_set_msaa(&wvr->cs, new_msaa_samples)) {
         if (wildcat_trace_enabled())
            mesa_logw("wildcat: native %ux MSAA framebuffer acquired\n",
                      new_msaa_samples);
      }
   }

   /*
    * A bind is the first place a mode change can become visible, so this is
    * where the cached scanout size is rechecked.  The end-of-frame path has a
    * second check for window systems that complete the mode switch later.
    * The kernel's 3D target follows the live CRTC; a viewport built from a
    * stale size makes it reject every draw.
    *
    * Only when the incoming framebuffer disagrees with the cached size,
    * because that is the only case that can be wrong: a fullscreen client's
    * framebuffer tracks the mode, so equality means the cache still matches
    * the CRTC and the re-query (drmModeGetResources plus a GetCrtc per CRTC)
    * would be pure overhead on the common path.
    */
   /*
    * A rebind needs to do nothing to a deferred colour clear any more: the
    * deferral is recorded against its own resource, so it survives the
    * attachment change and is run by whatever first reads that resource.
    *
    * This code used to materialise it against the outgoing framebuffer, and to
    * DROP it when the outgoing resource was hardware-owned -- on the reasoning
    * that a read would be filled from the hardware instead.  That reasoning does
    * not hold: wildcat_readback_plan() fills a read only for the resource that
    * is currently cbufs[0], which is exactly the one the rebind moved away from.
    * A double-buffered GLX client rebinds on every SwapBuffers, so the clear it
    * aimed at the buffer it was leaving was lost every frame, and
    * `gl-1.0-swapbuffers-behavior` and `gl-1.0-front-invalidate-back` both
    * failed on it.
    */

   wvr->binding_framebuffer = true;
   wvr->fallback_set_framebuffer_state(pipe, fb);
   wvr->binding_framebuffer = false;

   /*
    * ADOPTING A RECYCLED WINDOW-SYSTEM BACK BUFFER.
    *
    * The kernel's offscreen target is one scratch region per client, not
    * storage per resource, so binding a different colour resource leaves the
    * region holding the previous one's pixels and the new resource's pixels
    * elsewhere.  That is why a rebind normally hands ownership back to
    * software: the hardware cannot be authoritative for content it does not
    * hold.
    *
    * A window-system back buffer at a frame boundary is the exception, and it
    * is the whole game.  EGL_SWAP_BEHAVIOR defaults to EGL_BUFFER_DESTROYED
    * and GLX says the same of an undefined back buffer, so after a swap that
    * buffer HAS no defined previous content -- there is nothing to load, and
    * the hardware target is as authoritative as anything else.
    *
    * Without this, a client that rotates buffers is software-authoritative on
    * every single frame, and only a full native colour clear could win it back.
    * Quake III clears depth alone (RB_BeginDrawingView draws the sky over the
    * colour buffer instead), so it never did: measured under B.QS at 640x480,
    * five draws went native and every one after that diverted with
    * sw-owned-color, 12 frames in 45 s.
    *
    * The three conditions are all load-bearing:
    *   - softpipe_resource()->dt is what makes this a WINDOW-SYSTEM buffer and
    *     not an FBO.  An FBO's content must survive a rebind, and on a render
    *     node every framebuffer looks offscreen, so this is the only thing
    *     separating them.
    *   - frame_boundary means the bind follows a swap rather than a return
    *     from an FBO excursion in the middle of a frame, where the window
    *     buffer's earlier drawing is real and lives in the shadow.
    *   - target_bound means there is a hardware target to be authoritative.
    */
   adopt_window = new_offscreen && target_bound && !keep_native &&
                  wvr->frame_boundary && new_color &&
                  softpipe_resource(new_color)->dt != NULL;
   /* A new or unsupported offscreen resource starts software-authoritative.
    * A complete native clear is the only operation that can establish the
    * kernel reservation without needing its previous pixels; its success path
    * calls wildcat_vbuf_mark_native_color() and releases this gate. */
   if (adopt_window)
      wildcat_vbuf_mark_native_color(wvr);
   else if (new_offscreen && !(keep_native && target_bound))
      wildcat_vbuf_mark_software_color(wvr, new_color);
   /* Consumed here whatever the decision: a bind that did not adopt must not
    * leave the flag standing for a later one that should not. */
   wvr->frame_boundary = false;
   if (new_msaa && !wvr->cs.msaa_active)
      wildcat_vbuf_mark_software_color(wvr, fb->cbufs[0].texture);
   if (wildcat_trace_enabled() && fb && fb->nr_cbufs && fb->cbufs[0].texture)
      mesa_logw("wildcat: framebuffer %ux%u bind %#x -> %s%s\n",
                fb->width, fb->height, fb->cbufs[0].texture->bind,
                new_offscreen ? "offscreen" : "display",
                adopt_window ? " (adopted)" :
                new_offscreen && !target_bound ? " (software)" : "");
}

static void
wildcat_sync_blit_source(struct pipe_context *pipe,
                         struct wildcat_vbuf_render *wvr,
                         const struct pipe_blit_info *info)
{
   struct pipe_transfer *transfer = NULL;
   struct pipe_box box = info->src.box;
   void *ptr;

   if (wvr->native_color != info->src.resource)
      return;

   /* A negative blit extent describes a flip.  A transfer box cannot carry
    * that encoding, so map the same interval with a positive extent; the
    * saved softpipe blitter will still apply the original flip afterwards. */
   if (box.width < 0) {
      box.x += box.width;
      box.width = -box.width;
   }
   if (box.height < 0) {
      box.y += box.height;
      box.height = -box.height;
   }
   if (box.depth < 0) {
      box.z += box.depth;
      box.depth = -box.depth;
   }
   if (!box.width || !box.height || !box.depth)
      return;

   ptr = pipe->texture_map(pipe, info->src.resource, info->src.level,
                           PIPE_MAP_READ, &box, &transfer);
   if (ptr)
      pipe->texture_unmap(pipe, transfer);
}

static bool
wildcat_translate_packed_zs_blit(struct pipe_context *pipe,
                                 struct wildcat_vbuf_render *wvr,
                                 const struct pipe_blit_info *info)
{
   struct pipe_transfer *src_transfer = NULL, *dst_transfer = NULL;
   const struct pipe_box *src_box = &info->src.box;
   const struct pipe_box *dst_box = &info->dst.box;
   struct pipe_box src_map_box = *src_box;
   enum pipe_format src_format = info->src.resource->format;
   enum pipe_format dst_format = info->dst.resource->format;
   unsigned width = abs(src_box->width);
   unsigned height = abs(src_box->height);
   bool flip_x = src_box->width < 0;
   bool flip_y = src_box->height < 0;
   void *src, *dst;
   bool translated;

   if ((info->mask & PIPE_MASK_ZS) != PIPE_MASK_ZS ||
       info->mask & ~PIPE_MASK_ZS || info->filter != PIPE_TEX_FILTER_NEAREST ||
       info->scissor_enable || info->swizzle_enable || info->alpha_blend ||
       info->num_window_rectangles || info->sample0_only || info->dst_sample ||
       info->src.resource->nr_samples > 1 ||
       info->dst.resource->nr_samples > 1 ||
       !util_format_is_depth_and_stencil(src_format) ||
       !util_format_is_depth_and_stencil(dst_format) ||
       info->src.format != src_format || info->dst.format != dst_format ||
       !width || !height || src_box->depth <= 0 ||
       dst_box->width != width || dst_box->height != height ||
       dst_box->depth != src_box->depth)
      return false;

   if (info->render_condition_enable &&
       !softpipe_check_render_cond(wvr->softpipe))
      return true;

   if (flip_x) {
      src_map_box.x += src_map_box.width;
      src_map_box.width = width;
   }
   if (flip_y) {
      src_map_box.y += src_map_box.height;
      src_map_box.height = height;
   }

   src = pipe->texture_map(pipe, info->src.resource, info->src.level,
                           PIPE_MAP_READ, &src_map_box, &src_transfer);
   if (!src)
      return false;
   dst = pipe->texture_map(pipe, info->dst.resource, info->dst.level,
                           PIPE_MAP_WRITE, dst_box, &dst_transfer);
   if (!dst) {
      pipe->texture_unmap(pipe, src_transfer);
      return false;
   }

   translated = true;
   for (unsigned z = 0; translated && z < src_box->depth; z++) {
      uint8_t *dst_slice = (uint8_t *)dst +
                           (uint64_t)z * dst_transfer->layer_stride;
      const uint8_t *src_slice = (const uint8_t *)src +
                                 (uint64_t)z * src_transfer->layer_stride;

      for (unsigned y = 0; translated && y < height; y++) {
         unsigned src_y = flip_y ? height - 1u - y : y;

         if (!flip_x) {
            translated = util_format_translate(
               dst_format, dst_slice, dst_transfer->stride, 0, y,
               src_format, src_slice, src_transfer->stride, 0, src_y,
               width, 1);
            continue;
         }
         for (unsigned x = 0; translated && x < width; x++)
            translated = util_format_translate(
               dst_format, dst_slice, dst_transfer->stride, x, y,
               src_format, src_slice, src_transfer->stride,
               width - 1u - x, src_y, 1, 1);
      }
   }

   pipe->texture_unmap(pipe, dst_transfer);
   pipe->texture_unmap(pipe, src_transfer);
   return translated;
}

/*
 * ABI 1.97: glCopyTexSubImage from the bound native colour target on the
 * engine (DRM_WILDCAT_TEXCOPY_FROM_TARGET, the vendor's ICDCopyTexels), into
 * the destination's resident RGBA8 allocation -- no readback, no CPU copy, no
 * upload.  softpipe's copy of those texels is then stale, so the entry records
 * the rectangle and wildcat_vbuf_tex_settle reads it back before the CPU
 * touches the resource; the resource's timestamp is bumped so softpipe's
 * sampler caches let go of the old texels too.
 *
 * Taken only where the result is exactly the CPU copy's:
 *   - the destination has ONE resident entry, current, unpadded, RGBA8,
 *     level 0, holding the resource's own bytes (R8G8B8A8 through a
 *     texel-preserving swizzle), so a readback is the resource's rows;
 *   - the framebuffer stores alpha: GL copies 1.0 from one that has none, and
 *     the engine copies the unused byte, measured as 0 (probe/glwccopytex);
 *   - the copy is unscaled colour with nothing in the way, x unflipped, and
 *     y flipped exactly as the engine flips it: texture row dst_y + k takes
 *     source row src_y + h - 1 - k, which in resource rows is box.y + k
 *     under last_flip_y and box.y + h - 1 - k without it (the push-back's
 *     own mapping, wildcat_vbuf_box_target_top/_row).
 * WILDCAT_ENGINE_COPYTEX=0 keeps the CPU copy, for A/B.
 */
/* A new CopyTexImage has no sampler view yet.  When the copy defines the
 * entire level, reserve its native map now; the later identity view will find
 * this entry by resource and can sample it without a CPU upload. */
static struct wildcat_tex_entry *
wildcat_engine_copy_new_entry(struct wildcat_vbuf_render *wvr,
                              struct pipe_resource *dst)
{
   struct wildcat_tex_entry *e =
      wildcat_vbuf_tex_find(wvr, NULL, 0, WILDCAT_TEX_MODE_RGBA, 0);
   uint32_t address = 0;

   if (!e) {
      if (!wildcat_vbuf_tex_evict(wvr))
         return NULL;
      e = wildcat_vbuf_tex_find(wvr, NULL, 0, WILDCAT_TEX_MODE_RGBA, 0);
      assert(e);
   }
   while (wildcat_cs_tex_alloc(&wvr->cs, WC3C_TEX_TARGET_2D,
                               dst->width0, dst->height0, 1, 0,
                               DRM_WILDCAT_TEX_FORMAT_RGBA8, &address)) {
      if (errno != ENOSPC || !wildcat_vbuf_tex_evict(wvr))
         return NULL;
   }
   pipe_resource_reference(&e->res, dst);
   e->generation = softpipe_resource(dst)->timestamp;
   e->address[0] = address;
   e->target = WC3C_TEX_TARGET_2D;
   e->map_count = e->levels = 1;
   e->width = dst->width0;
   e->height = dst->height0;
   e->depth = 1;
   e->view_target = PIPE_TEXTURE_2D;
   e->view_format = PIPE_FORMAT_R8G8B8A8_UNORM;
   e->swizzle[0] = PIPE_SWIZZLE_X;
   e->swizzle[1] = PIPE_SWIZZLE_Y;
   e->swizzle[2] = PIPE_SWIZZLE_Z;
   e->swizzle[3] = PIPE_SWIZZLE_W;
   e->mode = WILDCAT_TEX_MODE_RGBA;
   e->format = DRM_WILDCAT_TEX_FORMAT_RGBA8;
   e->s_scale = e->t_scale = e->r_scale = 1.0f;
   e->last_use = ++wvr->tex_clock;
   return e;
}

static bool
wildcat_engine_copy_blit(struct wildcat_vbuf_render *wvr,
                         const struct pipe_blit_info *info)
{
   static int enabled = -1;
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   const struct pipe_box *src_box = &info->src.box;
   const struct pipe_box *dst_box = &info->dst.box;
   struct pipe_resource *dst = info->dst.resource;
   struct wildcat_tex_entry *e = NULL;
   struct wildcat_vbuf_map map;
   struct pipe_box box;
   const unsigned w = abs(src_box->width), h = abs(src_box->height);
   unsigned entries = 0, src_y;
   bool new_entry = false;

   if (enabled < 0)
      enabled = debug_get_bool_option("WILDCAT_ENGINE_COPYTEX", true);
   if (!enabled || !wvr->cs.texcopy_target_supported || !dst ||
       !info->src.resource || !fb->nr_cbufs ||
       fb->cbufs[0].texture != info->src.resource ||
       wvr->native_color != info->src.resource || fb->cbufs[0].level ||
       !wvr->cs.dest_alpha_supported ||
       !util_format_has_alpha(fb->cbufs[0].format) ||
       fb->cbufs[0].first_layer || info->src.level || info->dst.level ||
       dst->target != PIPE_TEXTURE_2D || dst->nr_samples > 1 ||
       dst->format != PIPE_FORMAT_R8G8B8A8_UNORM ||
       info->dst.format != PIPE_FORMAT_R8G8B8A8_UNORM ||
       (info->mask & PIPE_MASK_RGBA) != PIPE_MASK_RGBA ||
       (info->mask & PIPE_MASK_ZS) ||
       info->scissor_enable || info->swizzle_enable || info->alpha_blend ||
       info->num_window_rectangles || info->sample0_only || info->dst_sample ||
       info->render_condition_enable || wvr->cs.msaa_active ||
       !w || !h || src_box->width < 0 || src_box->depth != 1 ||
       dst_box->depth != 1 || dst_box->z || src_box->z ||
       dst_box->width != (int)w || dst_box->height != (int)h ||
       (src_box->height < 0) != wvr->last_flip_y)
      return false;
   if (wildcat_vbuf_map_compute(wvr, &map) != WC_MAP_OK || !map.sub_rect)
      return false;
   for (unsigned i = 0; i < wildcat_tex_slots(); i++)
      if (wvr->tex_cache[i].res == dst) {
         e = &wvr->tex_cache[i];
         entries++;
      }
   if (!entries && dst_box->x == 0 && dst_box->y == 0 &&
       w == dst->width0 && h == dst->height0 && !dst->last_level &&
       !(w & (w - 1u)) && !(h & (h - 1u)) && w <= 2048 && h <= 2048) {
      e = wildcat_engine_copy_new_entry(wvr, dst);
      if (!e)
         return false;
      entries = 1;
      new_entry = true;
   }
   if (entries != 1 || e->src_gem || e->map_count != 1 ||
       e->target != WC3C_TEX_TARGET_2D ||
       e->format != DRM_WILDCAT_TEX_FORMAT_RGBA8 ||
       e->mode != WILDCAT_TEX_MODE_RGBA || e->mirror_axes ||
       e->first_level || e->view_format != PIPE_FORMAT_R8G8B8A8_UNORM ||
       !wildcat_vbuf_swizzle_keeps_texels(e->view_format, e->swizzle) ||
       e->width != dst->width0 || e->height != dst->height0 ||
       e->generation != softpipe_resource(dst)->timestamp ||
       (!wvr->cs.tex_readback_large_supported &&
        (uint64_t)e->width * e->height * 4u > (2u << 20) - 0x300u)) {
      if (new_entry)
         wildcat_vbuf_tex_drop(wvr, e);
      return false;
   }

   box = *src_box;
   if (box.height < 0) {
      box.y += box.height;
      box.height = -box.height;
   }
   if (box.x < 0 || box.y < 0 || box.x + w > fb->width ||
       box.y + h > fb->height) {
      if (new_entry)
         wildcat_vbuf_tex_drop(wvr, e);
      return false;
   }
   /* The framebuffer's top-origin row `top` is target row
    * target_height - y_off - fb_height + top. */
   src_y = map.target_height - map.y_off - fb->height +
           wildcat_vbuf_box_target_top(wvr, &box);
   if (wildcat_cs_texcopy_target(&wvr->cs, e->address[0], e->width,
                                 e->height, (unsigned)box.x, src_y,
                                 (unsigned)dst_box->x, (unsigned)dst_box->y,
                                 w, h)) {
      if (wildcat_trace_enabled())
         mesa_logw("wildcat: engine texture copy refused: %s\n",
                   strerror(errno));
      if (new_entry)
         wildcat_vbuf_tex_drop(wvr, e);
      return false;
   }
   if (!e->engine_written) {
      e->engine_written = true;
      e->ew_x0 = dst_box->x;
      e->ew_y0 = dst_box->y;
      e->ew_x1 = dst_box->x + w;
      e->ew_y1 = dst_box->y + h;
   } else {
      e->ew_x0 = MIN2(e->ew_x0, (unsigned)dst_box->x);
      e->ew_y0 = MIN2(e->ew_y0, (unsigned)dst_box->y);
      e->ew_x1 = MAX2(e->ew_x1, (unsigned)dst_box->x + w);
      e->ew_y1 = MAX2(e->ew_y1, (unsigned)dst_box->y + h);
   }
   /* softpipe's sampler caches key on the timestamp; the entry follows it,
    * since the hardware copy is the current one. */
   softpipe_resource(dst)->timestamp++;
   e->generation = softpipe_resource(dst)->timestamp;
   e->dirty_generation = 0;
   wildcat_drops.engine_copies++;
   return true;
}

/*
 * An unscaled colour copy between two ordinary resources -- what
 * glCopyTexSubImage hands over from the window -- by format translation on
 * the CPU instead of softpipe's blitter, which runs a texturing shader through
 * the TGSI interpreter for every pixel: 102 ms for a 256x256 copy on this CPU
 * (probe/glwccopytex).  The source is already current in memory
 * (wildcat_sync_blit_source); the destination's write map records the rows it
 * touched, so a resident texture re-uploads only them at its next bind.
 * WILDCAT_COPY_TRANSLATE=0 keeps the blitter, for A/B.
 */
static bool
wildcat_translate_color_blit(struct pipe_context *pipe,
                             struct wildcat_vbuf_render *wvr,
                             const struct pipe_blit_info *info)
{
   static int enabled = -1;
   struct pipe_transfer *src_transfer = NULL, *dst_transfer = NULL;
   const struct pipe_box *src_box = &info->src.box;
   const struct pipe_box *dst_box = &info->dst.box;
   struct pipe_box src_map_box = *src_box;
   const enum pipe_format src_format = info->src.format;
   const enum pipe_format dst_format = info->dst.format;
   const unsigned width = abs(src_box->width);
   const unsigned height = abs(src_box->height);
   const bool flip_x = src_box->width < 0;
   const bool flip_y = src_box->height < 0;
   void *src, *dst;
   bool translated = true;

   if (enabled < 0)
      enabled = debug_get_bool_option("WILDCAT_COPY_TRANSLATE", true);
   if (!enabled || !info->src.resource || !info->dst.resource ||
       info->src.resource == info->dst.resource ||
       (info->mask & PIPE_MASK_ZS) ||
       (info->mask & util_format_get_mask(dst_format)) !=
          util_format_get_mask(dst_format) ||
       info->scissor_enable || info->swizzle_enable || info->alpha_blend ||
       info->num_window_rectangles || info->sample0_only || info->dst_sample ||
       info->src.resource->nr_samples > 1 ||
       info->dst.resource->nr_samples > 1 ||
       util_format_get_blocksize(src_format) !=
          util_format_get_blocksize(info->src.resource->format) ||
       util_format_get_blocksize(dst_format) !=
          util_format_get_blocksize(info->dst.resource->format) ||
       util_format_is_compressed(src_format) ||
       util_format_is_compressed(dst_format) ||
       util_format_is_depth_or_stencil(src_format) ||
       util_format_is_depth_or_stencil(dst_format) ||
       util_format_is_pure_integer(src_format) !=
          util_format_is_pure_integer(dst_format) ||
       util_format_is_srgb(src_format) || util_format_is_srgb(dst_format) ||
       !width || !height || src_box->depth != 1 || dst_box->depth != 1 ||
       dst_box->width != (int)width || dst_box->height != (int)height)
      return false;

   if (info->render_condition_enable &&
       !softpipe_check_render_cond(wvr->softpipe))
      return true;

   if (flip_x) {
      src_map_box.x += src_map_box.width;
      src_map_box.width = width;
   }
   if (flip_y) {
      src_map_box.y += src_map_box.height;
      src_map_box.height = height;
   }
   src = pipe->texture_map(pipe, info->src.resource, info->src.level,
                           PIPE_MAP_READ, &src_map_box, &src_transfer);
   if (!src)
      return false;
   dst = pipe->texture_map(pipe, info->dst.resource, info->dst.level,
                           PIPE_MAP_WRITE, dst_box, &dst_transfer);
   if (!dst) {
      pipe->texture_unmap(pipe, src_transfer);
      return false;
   }
   for (unsigned y = 0; translated && y < height; y++) {
      const unsigned src_y = flip_y ? height - 1u - y : y;

      if (!flip_x) {
         translated = util_format_translate(
            dst_format, dst, dst_transfer->stride, 0, y,
            src_format, src, src_transfer->stride, 0, src_y, width, 1);
         continue;
      }
      for (unsigned x = 0; translated && x < width; x++)
         translated = util_format_translate(
            dst_format, dst, dst_transfer->stride, x, y,
            src_format, src, src_transfer->stride, width - 1u - x, src_y,
            1, 1);
   }
   pipe->texture_unmap(pipe, dst_transfer);
   pipe->texture_unmap(pipe, src_transfer);
   return translated;
}

static bool
wildcat_native_msaa_resolve(const struct wildcat_vbuf_render *wvr,
                            const struct pipe_blit_info *info)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   const struct pipe_resource *src = info->src.resource;
   const struct pipe_resource *dst = info->dst.resource;

   if (!wvr->cs.msaa_active || !src || !dst || fb->nr_cbufs != 1 ||
       fb->cbufs[0].texture != src || src->nr_samples != wvr->cs.msaa_samples ||
       src->nr_storage_samples != src->nr_samples || dst->nr_samples > 1 ||
       dst->nr_storage_samples > 1 || src->format != dst->format ||
       info->src.format != info->dst.format || info->src.level ||
       info->dst.level || info->src.box.x || info->src.box.y ||
       info->src.box.z || info->dst.box.x || info->dst.box.y ||
       info->dst.box.z || info->src.box.depth != 1 ||
       info->dst.box.depth != 1 ||
       info->src.box.width != (int)src->width0 ||
       info->src.box.height != (int)src->height0 ||
       info->dst.box.width != (int)dst->width0 ||
       info->dst.box.height != (int)dst->height0 ||
       src->width0 != dst->width0 || src->height0 != dst->height0 ||
       (info->mask & PIPE_MASK_RGB) != PIPE_MASK_RGB ||
       (info->mask & PIPE_MASK_ZS) || info->dst_sample ||
       info->sample0_only || info->scissor_enable || info->swizzle_enable ||
       info->num_window_rectangles || info->render_condition_enable ||
       info->alpha_blend)
      return false;

   /* The kernel-owned resolver has already written this exact display target;
    * a Gallium blit would resolve the unrelated softpipe shadow over it. */
   return true;
}

/*
 * Keep Gallium's internal off-screen blits off the native draw backend.
 *
 * CopyTexImage is one such blit: softpipe temporarily renders a textured quad
 * into the new texture.  Letting our draw hook consume that quad puts its
 * pixels on the physical scanout instead and leaves the texture backing
 * untouched.  A blit whose destination is already the current framebuffer is
 * still an on-screen operation and retains the native path.
 */
/*
 * The ABI 1.45 native copy: same resource, no flip, colour only.  ABI 1.49
 * adds POSITIVE zoom: a scaled destination box whose ratio is exact in
 * signed 12.19 becomes the engine's CG_ZOOMX/CG_ZOOMY copy (glPixelZoom).
 * Coordinates go to the kernel as top-origin device rows using the same
 * orientation rule as the readback fill (last_flip_y); the kernel validates
 * against the live target and refuses anything it cannot express.  One
 * rightward 2x overlapping shape is measured; other scaled overlaps fall back.
 */
static bool
wildcat_native_copy_rect(struct wildcat_vbuf_render *wvr,
                         const struct pipe_blit_info *info,
                         bool flip_x, bool flip_y)
{
   const struct pipe_box *s = &info->src.box, *d = &info->dst.box;
   uint32_t zx, zy;
   int fbh, src_top, dst_top;

   if (!wvr->cs.copy_supported ||
       (wildcat_vbuf_fb_is_windowed_display(
           wvr, &wvr->softpipe->framebuffer) && !wvr->cs.hidden_draw))
      return false;
   if (info->src.resource != info->dst.resource ||
       wvr->native_color != info->src.resource)
      return false;
   if (info->mask != PIPE_MASK_RGBA)
      return false;
   if (info->scissor_enable || info->alpha_blend ||
       info->render_condition_enable || info->window_rectangle_include ||
       info->num_window_rectangles)
      return false;
   if (info->src.level || info->dst.level ||
       info->src.format != info->dst.format ||
       info->src.format != info->src.resource->format)
      return false;
   if (s->width <= 0 || s->height <= 0 ||
       d->width <= 0 || d->height <= 0 ||
       s->depth != 1 || d->depth != 1 || s->z || d->z)
      return false;
   zx = zy = WC_COPY_ZOOM_ONE;
   if (s->width != d->width || s->height != d->height) {
      uint64_t rx = ((uint64_t)d->width << 19) / (uint32_t)s->width;
      uint64_t ry = ((uint64_t)d->height << 19) / (uint32_t)s->height;

      /* Only ratios exact in s12.19 reproduce GL's coverage on the
       * engine; anything else stays on the CPU blit. */
      if (!wvr->cs.copy_zoom_supported ||
          rx == 0 || ry == 0 || rx > (0xfffull << 19) ||
          ry > (0xfffull << 19) ||
          (rx * (uint32_t)s->width) >> 19 != (uint32_t)d->width ||
          (rx * (uint32_t)s->width) & 0x7ffffu ||
          (ry * (uint32_t)s->height) >> 19 != (uint32_t)d->height ||
          (ry * (uint32_t)s->height) & 0x7ffffu)
         return false;
      zx = (uint32_t)rx;
      zy = (uint32_t)ry;
   }
   if (flip_x || flip_y) {
      /* The offscreen full-frame oracle proves X=-2 with Y=1 or -2.
       * The GL hook below admits the two-axis case only. */
      if (!flip_x || zx != 0x00100000u ||
          zy != (flip_y ? 0x00100000u : WC_COPY_ZOOM_ONE))
         return false;
      zx = (uint32_t)-(int32_t)zx;
      if (flip_y)
         zy = (uint32_t)-(int32_t)zy;
   }
   fbh = (int)wvr->softpipe->framebuffer.height;
   src_top = wvr->last_flip_y ? s->y : fbh - s->y - s->height;
   dst_top = wvr->last_flip_y ? d->y : fbh - d->y - d->height;
   if (src_top < 0 || dst_top < 0 || s->x < 0 || d->x < 0)
      return false;
   if (wildcat_cs_copy_rect(&wvr->cs, s->x, src_top, d->x, dst_top,
                            s->width, s->height, zx, zy))
      return false;
   wildcat_drops.hw_copies++;
   /* The destination changed under any resident sampled view of this
    * resource; the shadow is refreshed on demand by the ownership machinery,
    * exactly as after a native draw. */
   wildcat_vbuf_tex_invalidate_resource(wvr, info->dst.resource);
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: hardware copy %dx%d (%d,%d)->(%d,%d) top-origin "
                "(%d,%d)->(%d,%d)\n",
                s->width, s->height, s->x, s->y, d->x, d->y,
                s->x, src_top, d->x, dst_top);
   return true;
}

/* The 2x rightward same-row overlap is measured on the hardware.  Keep this
 * direct entry separate from the general blit path, whose overlap fallback
 * must preserve the source snapshot for every other shape. */
bool
wildcat_copy_zoom_overlap(struct pipe_context *pipe,
                          const struct pipe_blit_info *info)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);
   const struct pipe_box *s = &info->src.box, *d = &info->dst.box;

   if (!wvr || s->width <= 0 || s->height <= 0 ||
       d->width != 2 * s->width || d->height != s->height ||
       d->y != s->y || d->x <= s->x || d->x >= s->x + s->width)
      return false;
   return wildcat_native_copy_rect(wvr, info, false, false);
}

bool
wildcat_copy_negative_pixels(struct pipe_context *pipe,
                             const struct pipe_blit_info *info)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);

   return wvr && wildcat_native_copy_rect(wvr, info, true, true);
}

/* Snapshot the whole Z or stencil source before writing: this also makes an
 * overlapping copy safe without guessing a hardware walk direction.  Both
 * readback and write are ordered engine operations.
 */
static bool
wildcat_native_zs_copy(struct wildcat_vbuf_render *wvr,
                       const struct pipe_blit_info *info, bool stencil)
{
   const struct pipe_framebuffer_state *fb = &wvr->softpipe->framebuffer;
   const struct pipe_box *src = &info->src.box, *dst = &info->dst.box;
   struct wildcat_vbuf_map map;
   uint32_t *words;
   unsigned src_top, dst_top, width, height;
   bool copied;

   if (!(stencil ? wvr->cs.stencil_readback_supported &&
                    wvr->cs.stencil_write_supported :
                    wvr->cs.depth_readback_supported &&
                    wvr->cs.zs_write_supported) ||
       wvr->cs.msaa_active || wildcat_vbuf_framebuffer_multisampled(wvr) ||
       !fb->zsbuf.texture || info->src.resource != fb->zsbuf.texture ||
       info->dst.resource != fb->zsbuf.texture ||
       (stencil ? wvr->native_stencil != fb->zsbuf.texture :
                  wvr->native_depth != fb->zsbuf.texture ||
                  wvr->software_depth == fb->zsbuf.texture) ||
       fb->zsbuf.level || fb->zsbuf.first_layer || fb->zsbuf.last_layer ||
       info->src.level || info->dst.level ||
       info->src.format != fb->zsbuf.format ||
       info->dst.format != fb->zsbuf.format ||
       info->mask != (stencil ? PIPE_MASK_S : PIPE_MASK_Z) ||
       info->scissor_enable || info->swizzle_enable || info->alpha_blend ||
       info->render_condition_enable || info->window_rectangle_include ||
       info->num_window_rectangles || info->sample0_only || info->dst_sample ||
       src->depth != 1 || dst->depth != 1 || src->z || dst->z ||
       src->x < 0 || src->y < 0 || dst->x < 0 || dst->y < 0 ||
       src->width <= 0 || src->height <= 0 ||
       src->width != dst->width || src->height != dst->height ||
       wildcat_vbuf_map_compute(wvr, &map) != WC_MAP_OK || !map.sub_rect)
      return false;
   width = (unsigned)src->width;
   height = (unsigned)src->height;
   if (width > map.fb_width - (unsigned)src->x ||
       height > map.fb_height - (unsigned)src->y ||
       width > map.fb_width - (unsigned)dst->x ||
       height > map.fb_height - (unsigned)dst->y ||
       (unsigned)src->x >= map.fb_width ||
       (unsigned)src->y >= map.fb_height ||
       (unsigned)dst->x >= map.fb_width ||
       (unsigned)dst->y >= map.fb_height ||
       (uint64_t)width * height > SIZE_MAX / sizeof(*words))
      return false;
   words = malloc((size_t)width * height * sizeof(*words));
   if (!words)
      return false;
   src_top = wildcat_vbuf_box_target_top(wvr, src);
   dst_top = wildcat_vbuf_box_target_top(wvr, dst);
   copied = !wildcat_cs_readback(&wvr->cs,
                                 stencil ? DRM_WILDCAT_READBACK_STENCIL :
                                           DRM_WILDCAT_READBACK_DEPTH,
                                 (unsigned)src->x, src_top, width, height,
                                 words, width * sizeof(*words)) &&
            !(stencil ?
              wildcat_cs_stencil_write(&wvr->cs, (unsigned)dst->x, dst_top,
                                       width, height, words,
                                       width * sizeof(*words)) :
              wildcat_cs_zs_write(&wvr->cs, (unsigned)dst->x, dst_top,
                                   width, height, words,
                                   width * sizeof(*words)));
   free(words);
   if (!copied)
      return false;
   if (stencil) {
      wildcat_vbuf_mark_native_stencil(wvr);
      wildcat_drops.hw_stencil_copies++;
   } else {
      wildcat_vbuf_mark_native_depth(wvr);
      wildcat_drops.hw_depth_copies++;
   }
   return true;
}

/* st_CopyPixels calls this after checking GL fragment and pixel-transfer state.
 * Gallium's generic blit admission rejects this depth format before the
 * Wildcat pipe->blit hook can see it. */
bool
wildcat_copy_depth_pixels(struct pipe_context *pipe,
                          const struct pipe_blit_info *info)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);

   return wvr && wildcat_native_zs_copy(wvr, info, false);
}

bool
wildcat_copy_stencil_pixels(struct pipe_context *pipe,
                            const struct pipe_blit_info *info)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);

   return wvr && wildcat_native_zs_copy(wvr, info, true);
}

/* st_DrawPixels has already unpacked the GL input into a temporary depth
 * texture.  Its row zero is the GL bottom row; ZS_WRITE takes top rows first.
 * This first arm is limited to the fullscreen 1:1 target and a native-owned
 * depth plane, so a partial write cannot overwrite unrelated software depth.
 * A full-size X client can hold hidden membership before its first color
 * draw; the depth store and the complete 1:1 mapping below are unchanged.
 */
bool
wildcat_draw_depth_pixels(struct pipe_context *pipe,
                          struct pipe_resource *pixels,
                          int x, int y, unsigned width, unsigned height)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);
   const struct pipe_framebuffer_state *fb;
   struct wildcat_vbuf_map map;
   struct pipe_transfer *transfer = NULL;
   struct pipe_box box;
   const uint8_t *ptr;
   uint32_t *words;
   bool written;
   const struct util_format_description *desc =
      pixels ? util_format_description(pixels->format) : NULL;

   if (!wvr || !pixels || !width || !height || x < 0 || y < 0 ||
       !wvr->cs.zs_write_supported ||
       wvr->cs.offscreen_target ||
       wvr->cs.msaa_active || wildcat_vbuf_framebuffer_multisampled(wvr) ||
       pixels->width0 != width || pixels->height0 != height ||
       !desc || !util_format_has_depth(desc))
      return false;
   fb = &wvr->softpipe->framebuffer;
   if (!fb->zsbuf.texture || wvr->native_depth != fb->zsbuf.texture ||
       wvr->software_depth == fb->zsbuf.texture ||
       fb->zsbuf.level || fb->zsbuf.first_layer || fb->zsbuf.last_layer ||
       wildcat_vbuf_map_compute(wvr, &map) != WC_MAP_OK || !map.sub_rect ||
       map.fb_width != map.target_width ||
       map.fb_height != map.target_height || map.y_off ||
       (unsigned)x >= map.fb_width || (unsigned)y >= map.fb_height ||
       width > map.fb_width - (unsigned)x ||
       height > map.fb_height - (unsigned)y ||
       (uint64_t)width * height > SIZE_MAX / sizeof(*words))
      return false;
   words = malloc((size_t)width * height * sizeof(*words));
   if (!words)
      return false;
   box.x = box.y = box.z = 0;
   box.width = width;
   box.height = height;
   box.depth = 1;
   ptr = pipe->texture_map(pipe, pixels, 0, PIPE_MAP_READ, &box, &transfer);
   if (!ptr) {
      free(words);
      return false;
   }
   for (unsigned row = 0; row < height; row++) {
      uint32_t *dst = words + (size_t)row * width;
      const uint8_t *src = ptr + (size_t)(height - row - 1u) *
                                 transfer->stride;

      util_format_unpack_z_32unorm(pixels->format, dst, src, width);
      for (unsigned col = 0; col < width; col++)
         dst[col] &= 0xffffff00u;
   }
   pipe->texture_unmap(pipe, transfer);
   written = !wildcat_cs_zs_write(&wvr->cs, (unsigned)x,
                                   map.fb_height - (unsigned)y - height,
                                   width, height, words,
                                   width * sizeof(*words));
   free(words);
   if (!written)
      return false;
   wildcat_vbuf_mark_native_depth(wvr);
   wildcat_drops.hw_depth_drawpixels++;
   return true;
}

/* The state tracker has converted each GL source row into one 8-bit stencil
 * value per native word and reversed the rows to top-origin target order.
 * Keep this arm on a fully mapped display target with native-owned stencil:
 * a partial engine write must not leave the surrounding software shadow as
 * the only copy of any live stencil pixels.
 */
bool
wildcat_draw_stencil_pixels(struct pipe_context *pipe,
                            int x, int y, unsigned width, unsigned height,
                            const uint32_t *pixels)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);
   const struct pipe_framebuffer_state *fb;
   struct wildcat_vbuf_map map;

   if (!wvr || !pixels || !width || !height || x < 0 || y < 0 ||
       !wvr->cs.stencil_write_supported ||
       wvr->cs.offscreen_target ||
       wvr->cs.msaa_active || wildcat_vbuf_framebuffer_multisampled(wvr))
      return false;
   fb = &wvr->softpipe->framebuffer;
   if (!fb->zsbuf.texture || wvr->native_stencil != fb->zsbuf.texture ||
       fb->zsbuf.level || fb->zsbuf.first_layer || fb->zsbuf.last_layer ||
       wildcat_vbuf_map_compute(wvr, &map) != WC_MAP_OK || !map.sub_rect ||
       map.fb_width != map.target_width ||
       map.fb_height != map.target_height || map.y_off ||
       (unsigned)x >= map.fb_width || (unsigned)y >= map.fb_height ||
       width > map.fb_width - (unsigned)x ||
       height > map.fb_height - (unsigned)y ||
       (uint64_t)width * height > SIZE_MAX / sizeof(*pixels))
      return false;
   if (wildcat_cs_stencil_write(&wvr->cs, (unsigned)x,
                                 map.fb_height - (unsigned)y - height,
                                 width, height, pixels,
                                 width * sizeof(*pixels)))
      return false;
   wildcat_vbuf_mark_native_stencil(wvr);
   wildcat_drops.hw_stencil_drawpixels++;
   return true;
}

static void
wildcat_blit(struct pipe_context *pipe, const struct pipe_blit_info *info)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);
   const struct pipe_framebuffer_state *fb;
   bool dst_bound = false;

   if (!wvr)
      return;

   /* Both arms below read or write surfaces a batched draw may still be
    * queued against, so drain it before either of them runs. */
   (void)wildcat_cs_flush(&wvr->cs);

   if (wildcat_native_msaa_resolve(wvr, info)) {
      if (wvr->cs.x11_client && wvr->cs.double_buffered) {
         struct wildcat_snapshot_slot slot;
         struct pipe_resource *res = info->dst.resource;
         uint32_t gem = wildcat_vbuf_resource_gem_handle(wvr, res);

         /* X receives the single-sample resolve buffer, not the bound
          * multisample resource. Identify its producer before Present so
          * X can retain the already-resolved exclusive display image. */
         bool associated = gem &&
            wildcat_cs_snapshot_get(&wvr->cs, res, gem,
                                     res->width0, res->height0, true, &slot);

         if (wildcat_trace_enabled())
            mesa_logw("wildcat: X resolve gem %u associated %u\n",
                      gem, associated);
      }
      if (wildcat_trace_enabled())
         mesa_logw("wildcat: native multisample resolve already completed by hardware\n");
      return;
   }

   fb = &wvr->softpipe->framebuffer;
   for (unsigned i = 0; i < fb->nr_cbufs; i++)
      if (fb->cbufs[i].texture == info->dst.resource) {
         dst_bound = true;
         break;
      }
   if (fb->zsbuf.texture == info->dst.resource)
      dst_bound = true;

   if (dst_bound && wildcat_native_zs_copy(wvr, info, false))
      return;

   /* A ZS blit samples softpipe's packed resource.  Refresh every plane the
    * hardware owns, independently: stencil-only ownership must not depend on
    * native depth, and a depth-only copy must still preserve native stencil in
    * the destination's packed words. */
   if ((info->mask & PIPE_MASK_ZS) &&
       fb->zsbuf.texture == info->src.resource) {
      if (wvr->native_depth == info->src.resource ||
          wvr->native_stencil == info->src.resource)
         wildcat_vbuf_sync_native_zs(pipe, wvr);
      else if (info->mask & PIPE_MASK_Z)
         wildcat_vbuf_materialize_shadow_depth(pipe, wvr);
   }

   /*
    * ABI 1.45: an unscaled, unflipped colour copy within the bound native
    * colour target takes the vendor's in-framebuffer engine copy.  This is
    * exactly the shape Mesa's blit_copy_pixels() hands over for the unzoomed
    * untransferred glCopyPixels, and exactly the shape the dst_bound arm
    * below gets wrong: softpipe's CPU blit copies a software shadow the
    * hardware never wrote (gl-1.0-scissor-copypixels,
    * docs/12-buffers-and-presentation.md section 12.8).
    */
   if (dst_bound && !(info->mask & PIPE_MASK_ZS) &&
       wildcat_native_copy_rect(wvr, info, false, false))
      return;

   if (dst_bound) {
      /* A scissored FBO blit preserves untouched destination pixels.  The
       * softpipe blitter reads and writes resource memory, so first stage
       * both hardware-owned surfaces and run its draws with its own backend. */
      wildcat_sync_blit_source(pipe, wvr, info);
      if ((info->mask & PIPE_MASK_RGBA) &&
          wvr->native_color == info->dst.resource) {
         struct pipe_box box = {0, 0, 0, fb->width, fb->height, 1};
         struct pipe_transfer *transfer = NULL;
         void *ptr = pipe->texture_map(pipe, info->dst.resource,
                                       info->dst.level, PIPE_MAP_READ,
                                       &box, &transfer);

         if (ptr) {
            pipe->texture_unmap(pipe, transfer);
            wildcat_vbuf_mark_software_color(wvr, info->dst.resource);
         }
      }
      wvr->software_render = true;
      wildcat_software_render_wvr = wvr;
      draw_set_rasterize_stage(wvr->softpipe->draw, wvr->fallback_stage);
      draw_set_render(wvr->softpipe->draw, wvr->softpipe->vbuf_backend);
      wvr->fallback_blit(pipe, info);
      draw_set_rasterize_stage(wvr->softpipe->draw, wvr->native_stage);
      draw_set_render(wvr->softpipe->draw, &wvr->base);
      wildcat_software_render_wvr = NULL;
      wvr->software_render = false;
      if ((info->mask & PIPE_MASK_RGBA) &&
          fb->nr_cbufs && fb->cbufs[0].texture == info->dst.resource)
         wildcat_vbuf_mark_software_color(wvr, info->dst.resource);
      if ((info->mask & PIPE_MASK_Z) &&
          fb->zsbuf.texture == info->dst.resource)
         wildcat_vbuf_mark_software_depth(wvr, info->dst.resource);
      if ((info->mask & PIPE_MASK_S) &&
          fb->zsbuf.texture == info->dst.resource)
         wildcat_vbuf_mark_software_stencil(wvr, info->dst.resource);
      return;
   }

   /* ABI 1.97: framebuffer to resident texture on the engine. */
   if (!dst_bound && wildcat_engine_copy_blit(wvr, info))
      return;

   wildcat_sync_blit_source(pipe, wvr, info);

   /* softpipe intentionally cannot advertise shader stencil export to this
    * fixed-function driver.  Perform exact, unscaled packed-ZS copies through
    * Mesa's CPU format translator instead; it converts depth and stencil
    * independently and preserves both components. */
   if (wildcat_translate_packed_zs_blit(pipe, wvr, info)) {
      wildcat_vbuf_tex_invalidate_resource(wvr, info->dst.resource);
      wildcat_vbuf_invalidate_native_color(wvr, info->dst.resource);
      wildcat_vbuf_invalidate_native_depth(wvr, info->dst.resource);
      wildcat_vbuf_invalidate_native_stencil(wvr, info->dst.resource);
      return;
   }
   /* The write map keeps any resident view and notes its rows, so only the
    * hardware colour copy of the destination needs dropping. */
   if (wildcat_translate_color_blit(pipe, wvr, info)) {
      wildcat_vbuf_invalidate_native_color(wvr, info->dst.resource);
      return;
   }

   /* The saved pipe hook alone is insufficient: softpipe's blitter eventually
    * calls pipe->draw_vbo, and the draw module also retains the rasterize stage
    * installed by this backend.  Switch both pieces for the duration. */
   wvr->software_render = true;
   wildcat_software_render_wvr = wvr;
   draw_set_rasterize_stage(wvr->softpipe->draw, wvr->fallback_stage);
   draw_set_render(wvr->softpipe->draw, wvr->softpipe->vbuf_backend);
   wvr->fallback_blit(pipe, info);
   draw_set_rasterize_stage(wvr->softpipe->draw, wvr->native_stage);
   draw_set_render(wvr->softpipe->draw, &wvr->base);
   wildcat_software_render_wvr = NULL;
   wvr->software_render = false;

   /* Render-to-texture writes do not increment softpipe_resource::timestamp.
    * Drop any resident hardware view explicitly so its next use maps the
    * freshly flushed software destination instead of false-hitting old texels. */
   wildcat_vbuf_tex_invalidate_resource(wvr, info->dst.resource);
   wildcat_vbuf_invalidate_native_color(wvr, info->dst.resource);
   wildcat_vbuf_invalidate_native_depth(wvr, info->dst.resource);
   wildcat_vbuf_invalidate_native_stencil(wvr, info->dst.resource);
}

static void
wildcat_flush(struct pipe_context *pipe, struct pipe_fence_handle **fence,
              unsigned flags)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);
   const struct pipe_framebuffer_state *fb;
   bool window_frame;

   if (!wvr) {
      /* Should not happen: only installed alongside the backend. */
      return;
   }

   fb = &wvr->softpipe->framebuffer;
   window_frame = (flags & PIPE_FLUSH_END_OF_FRAME) &&
      wvr->cs.render_node && wvr->cs.offscreen_target &&
      fb->nr_cbufs == 1 && fb->cbufs[0].texture &&
      softpipe_resource(fb->cbufs[0].texture)->dt != NULL;

   if (wildcat_trace_enabled())
      mesa_logw("wildcat: flush%s, render %s\n",
                flags & PIPE_FLUSH_END_OF_FRAME ? " end-of-frame" : "",
                wvr->cs.render_pending ? "pending" : "already drained");

   /*
    * The presented-copy (see disp_flushed): the swap's flush sequence ends
    * with the PRESENTED attachment, so disp_flushed[0] is the buffer the
    * window now shows and disp_flushed[1] -- the other attachment -- is the
    * post-swap front, whose logical content is exactly the presented
    * shadow.  [0]'s shadow is fresh whichever way: as native_color its own
    * flush freshened it from the glass; otherwise its checkpoint was the
    * truth all along.  Raw shadow-to-shadow -- both maps are refused by
    * the readback plan, so neither touches the glass.  Consumed only by an
    * end-of-frame flush; any other flush drops the pair.
    */
   if ((flags & PIPE_FLUSH_END_OF_FRAME) &&
       wvr->disp_flushed[0] && wvr->disp_flushed[1] && wvr->disp_last &&
       wvr->disp_flushed[0] != wvr->disp_flushed[1] &&
       wvr->disp_flushed[0]->width0 == wvr->disp_flushed[1]->width0 &&
       wvr->disp_flushed[0]->height0 == wvr->disp_flushed[1]->height0) {
      struct pipe_resource *src = wvr->disp_last;
      struct pipe_resource *dst = src == wvr->disp_flushed[0] ?
         wvr->disp_flushed[1] : wvr->disp_flushed[0];
      struct pipe_transfer *ts = NULL, *td = NULL;
      struct pipe_box box = {0};
      void *ps, *pd;

      box.width = (int)src->width0;
      box.height = (int)src->height0;
      box.depth = 1;
      ps = pipe->texture_map(pipe, src, 0, PIPE_MAP_READ, &box, &ts);
      pd = pipe->texture_map(pipe, dst, 0, PIPE_MAP_WRITE, &box, &td);
      if (ps && pd && ts && td) {
         unsigned row_bytes = (unsigned)box.width * 4u;

         for (int y = 0; y < box.height; y++)
            memcpy((char *)pd + (size_t)y * td->stride,
                   (const char *)ps + (size_t)y * ts->stride,
                   MIN2(row_bytes, (unsigned)MIN2(ts->stride, td->stride)));
         if (wildcat_trace_enabled())
            mesa_logw("wildcat: swap fix-up %dx%d shadow copy\n",
                      box.width, box.height);
      }
      if (pd && td)
         pipe->texture_unmap(pipe, td);
      if (ps && ts)
         pipe->texture_unmap(pipe, ts);
   } else if ((flags & PIPE_FLUSH_END_OF_FRAME) && wildcat_trace_enabled()) {
      mesa_logw("wildcat: no swap fix-up: reg %p/%p last %p\n",
                (void *)wvr->disp_flushed[0], (void *)wvr->disp_flushed[1],
                (void *)wvr->disp_last);
   }
   wvr->disp_last = NULL;

   /*
    * A render node's drawable is rendered into an owned kernel target, so at
    * end of frame the winsys buffer the compositor will import still holds
    * nothing.  Materialise the target into it before the loader looks.
    *
    * This is the STAGED path, and it is labelled as such deliberately: it
    * performs the GPU -> RAM leg every frame, which is the thing the B.QS hot
    * path exists to avoid.  It is here because it is the shortest route to a
    * correct pixel and it reuses components that are already proved; it is not
    * the accelerated hot path and must never be reported as one.  The
    * replacements are the engine copies of docs/12-buffers-and-presentation.md
    * section 12.12.4 and the scanout lease of section 12.12.5.
    */
   /*
    * ...and the replacement has arrived for a scanout lease: ABI 1.64 reports
    * that the hardware frame is independently persistent, so nothing reads the
    * staged buffer and the producer can skip its most expensive operation.
    * Windowed composition keeps staging because TEXCOPY is only an
    * opportunistic fast path; if the producer wins the next-frame race, the
    * consumer falls back to this stable buffer.
    */
   /*
    * ...and ABI 1.66 takes it for windows: the frame goes into the buffer's
    * snapshot texture, which the compositor samples in place, and the staging
    * readback stops once it does (wildcat_vbuf_present_snapshot).
    */
   if ((flags & PIPE_FLUSH_END_OF_FRAME) && wvr->cs.render_node &&
       !wvr->cs.target_copied && !wildcat_vbuf_present_snapshot(pipe, wvr, true) &&
       wvr->cs.offscreen_target)
      (void)wildcat_vbuf_stage_offscreen_color(pipe, wvr);

   if ((flags & PIPE_FLUSH_END_OF_FRAME) && wvr->cs.x11_client &&
       !wvr->cs.offscreen_target && wvr->softpipe->framebuffer.nr_cbufs &&
       !wildcat_vbuf_present_snapshot(pipe, wvr, true)) {
      struct pipe_resource *res = wvr->softpipe->framebuffer.cbufs[0].texture;

      if (res && res == wvr->native_color)
         wildcat_vbuf_freshen_resource(pipe, wvr, res, 0, 0);
   }

   /* The next window-system colour buffer to be bound is a recycled back
    * buffer with no defined content; see the adoption site in
    * wildcat_set_framebuffer_state(). */
   if (flags & PIPE_FLUSH_END_OF_FRAME) {
      wvr->frame_boundary = true;
      wvr->frame_serial++;
   }

   wvr->fallback_flush(pipe, fence, flags);
   /*
    * X may complete a fullscreen mode switch while processing this first
    * window-system flush.  Give a newly sized display drawable one more
    * one-shot check before its next render.  A normal window pays two mode
    * queries when it is created or resized; steady-state frames pay none.
    * See docs/12-buffers-and-presentation.md section 12.2.4.
    */
   if ((flags & PIPE_FLUSH_END_OF_FRAME) &&
       wvr->scanout_transition_pending) {
      wvr->scanout_transition_pending = false;
      wvr->scanout_recheck_before_render = true;
   }
   if (flags & PIPE_FLUSH_END_OF_FRAME) {
      if (wildcat_drops.last_frame_end)
         wildcat_drops.outside_ns +=
            os_time_get_nano() - wildcat_drops.last_frame_end;
      wildcat_drops.frames++;
      if (window_frame) {
         /*
          * A render-node window is physically an explicit target, but its
          * END_OF_FRAME is still a presentation boundary.  FRAME drains the
          * target and publishes it to an active scanout lease; generic FINISH
          * deliberately does not.  Treating every explicit target like an
          * FBO left the lease in DRAWING forever, so PRESENT returned EAGAIN
          * while the client continued rendering undisplayed frames.
          */
         int64_t t0 = os_time_get_nano();

         wildcat_cs_swap(&wvr->cs);
         wildcat_drops.swap_ns += os_time_get_nano() - t0;
         wildcat_drops.swap_count = wvr->cs.swap_count;
         wildcat_drops.swap_submit_ns = wvr->cs.swap_submit_ns;
         wildcat_drops.tex_blocks_peak = MAX2(wildcat_drops.tex_blocks_peak,
                                              wvr->cs.tex_blocks_peak);
         wildcat_drops.draw_ns = wvr->cs.submit_ns;
         wildcat_drops.submit_count = wvr->cs.submit_count;
      } else if (wvr->cs.offscreen_target) {
         int64_t t0 = os_time_get_nano();

         /* A pbuffer/FBO is never presented.  Its end-of-frame operation is
          * the render-finished boundary; SUBMIT_SWAP is display policy and an
          * explicit target has no front/back pair. */
         (void)wildcat_cs_finish(&wvr->cs);
         wildcat_drops.finish_ns += os_time_get_nano() - t0;
      } else {
         int64_t t0 = os_time_get_nano();

         wildcat_cs_swap(&wvr->cs);
         wildcat_drops.swap_ns += os_time_get_nano() - t0;
         /* The cs owns the split because it owns the two ioctls; the report
          * lives here, so mirror it rather than reach across at atexit time. */
         wildcat_drops.swap_count = wvr->cs.swap_count;
         wildcat_drops.swap_submit_ns = wvr->cs.swap_submit_ns;
         wildcat_drops.tex_blocks_peak = MAX2(wildcat_drops.tex_blocks_peak,
                                              wvr->cs.tex_blocks_peak);
         wildcat_drops.state_full = wvr->cs.begin_full;
         wildcat_drops.state_partial = wvr->cs.begin_partial;
         wildcat_drops.state_skipped = wvr->cs.begin_skipped;
         wildcat_drops.swap_wait_ns = wvr->cs.swap_wait_ns;
         /* Batching moves the DRAW submission away from the draw that caused
          * it, so the cs owns that clock and these counters too. */
         wildcat_drops.draw_ns = wvr->cs.submit_ns;
         wildcat_drops.submit_count = wvr->cs.submit_count;
         wildcat_drops.batch_full_entries = wvr->cs.batch_full_entries;
         wildcat_drops.batch_full_words = wvr->cs.batch_full_words;
         wildcat_drops.batch_boundary = wvr->cs.batch_boundary;
         wildcat_drops.batch_draws_max = wvr->cs.batch_draws_max;
         wildcat_drops.bo_stalls = wvr->cs.bo_stalls;
         wildcat_drops.bo_words = wvr->cs.bo_words;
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
      if (wildcat_vbuf_fb_is_scanout(wvr)) {
         const bool was_hidden = wvr->cs.hidden_draw;

         if (!wildcat_cs_set_double_buffer(&wvr->cs, true) &&
             wvr->cs.x11_client && was_hidden && wvr->cs.double_buffered)
            wildcat_cs_swap(&wvr->cs);
      }
      else if (wildcat_vbuf_fb_is_windowed_display(wvr,
                                                  &wvr->softpipe->framebuffer))
         (void)wildcat_cs_set_hidden_draw(&wvr->cs, true);
      else
         wildcat_cs_set_double_buffer(&wvr->cs, false);
      wildcat_drops.last_frame_end = os_time_get_nano();
   } else if (flags & PIPE_FLUSH_HINT_FINISH) {
      /* glFinish: st_finish() waits on the fence it gets back, so reach the
       * render-finished point here and hand back softpipe's signalled one. */
      int64_t t0 = os_time_get_nano();

      wildcat_cs_finish(&wvr->cs);
      wildcat_drops.finish_ns += os_time_get_nano() - t0;
      wildcat_drops.flush_finishes++;
   } else {
      /*
       * glFlush, and every flush st/mesa makes for itself: submit the batch
       * and do not wait.  The vendor's glFlush waits for nothing but the
       * request buffer it is about to reuse (docs section 8.15.1).  A CPU
       * access that needs finished pixels drains its own way: every
       * readback runs wildcat_cs_finish() first.  A fence asked for here is
       * a real one, and waiting on it issues the FINISH.  The submit's time
       * is the cs's own DRAW clock.
       */
      (void)wildcat_cs_flush(&wvr->cs);
      wildcat_drops.flush_submits++;
      if (fence && wvr->cs.render_pending) {
         struct pipe_fence_handle *f =
            wildcat_fence_create(pipe->screen, wvr->cs.last_draw_seq);

         if (f) {
            /* Replaces softpipe's constant fence, which holds no
             * reference. */
            *fence = f;
         } else {
            wildcat_cs_finish(&wvr->cs);
         }
      }
   }
   wildcat_vbuf_tex_reap_unused(wvr);
}

/*
 * Front-buffer flush: freshen the shadow BEFORE the window-system copy.
 *
 * A single-buffered GL client's glFlush/glFinish makes st/mesa present the
 * front buffer: the loader (DRI3 present, DRI2 fake-front and drisw putimage
 * alike) copies the client's OWN buffer -- softpipe's CPU resource -- into the
 * window, and the DDX paints that rectangle at the WINDOW'S POSITION on the
 * very glass this driver renders to.  That resource is only ever as fresh as
 * the last readback fill, so the copy painted ONE-MATERIALIZATION-OLD pixels
 * over the just-rendered band whenever the window overlapped it.  Piglit
 * creates every window at (0,0) -- exactly on the band -- which is why a
 * windowed single-visual piglit read came back one clear behind while a plain
 * client at (200,300) read correctly on the same build: the same stale copy
 * landed where nothing would ever read it.  Position was the ONLY ingredient
 * (background pixel, expose wait, pointer position and DRI3-vs-DRI2 were all
 * eliminated by measurement).
 *
 * The fix is to fill the resource from the render target first, with the very
 * readback path glReadPixels uses -- a READ transfer map of the full level;
 * wildcat_texture_map fills it and honours software ownership.  The copy then
 * carries the pixels the hardware just drew: at (0,0) it rewrites the band
 * with its own bytes, and the window shows the real rendering.  A window
 * partially overlapping the band still stomps it with SHIFTED (now fresh)
 * pixels -- the pre-existing placement limitation of this stack's windowed
 * model, unchanged by this hook.
 *
 * Cost: one framebuffer-sized readback per front flush, paid only by
 * single-buffered (or front-drawing) clients; swaps do not come here.
 */
static void (*wildcat_orig_flush_frontbuffer)(struct pipe_screen *,
                                              struct pipe_context *,
                                              struct pipe_resource *,
                                              unsigned, unsigned, void *,
                                              unsigned, struct pipe_box *);

/* Register a windowed display attachment sighting for the end-of-frame
 * presented-copy; see the disp_flushed field.  Called from every path a
 * display attachment's flush can take (flush_resource, the drisw screen
 * hook, and the freshen itself -- the dri3 front flush reaches only the
 * latter two). */
static void
wildcat_vbuf_disp_note(struct wildcat_vbuf_render *wvr,
                       struct pipe_resource *resource)
{
   unsigned dw, dh;

   if (!resource ||
       !(resource->bind & (PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET)) ||
       wvr->cs.double_buffered || resource == wvr->software_color)
      return;
   if (!wildcat_screen_scanout(wvr->screen, &dw, &dh) ||
       (resource->width0 == dw && resource->height0 == dh))
      return;
   if (wvr->disp_flushed[0] != resource) {
      pipe_resource_reference(&wvr->disp_flushed[1], wvr->disp_flushed[0]);
      pipe_resource_reference(&wvr->disp_flushed[0], resource);
   }
   wvr->disp_last = resource;
}

static void
wildcat_vbuf_freshen_resource(struct pipe_context *pipe,
                              struct wildcat_vbuf_render *wvr,
                              struct pipe_resource *resource,
                              unsigned level, unsigned layer)
{
   wildcat_vbuf_disp_note(wvr, resource);
   {
   struct pipe_transfer *t = NULL;
   struct pipe_box box = {0};
   void *ptr;

   box.width = (int)u_minify(resource->width0, level);
   box.height = (int)u_minify(resource->height0, level);
   box.z = (int)layer;
   box.depth = 1;
   /* A READ map of the full level: wildcat_texture_map fills it from the
    * render target with the very path glReadPixels uses, honouring software
    * ownership; the unmap is immediate.  The override lets the plan fill an
    * UNBOUND sibling here and only here (see the field's comment); without
    * it the swap-time sibling freshen silently became a no-op and the
    * present copy painted the front buffer's stale bytes. */
   wvr->freshen_target = resource;
   ptr = pipe->texture_map(pipe, resource, level, PIPE_MAP_READ, &box, &t);
   if (ptr && t)
      pipe->texture_unmap(pipe, t);
   wvr->freshen_target = NULL;
   if (wildcat_trace_enabled())
      mesa_logw("wildcat: freshened %dx%d level %u res %p (native_color %p) "
                "before the window-system copy\n", box.width, box.height,
                level, (void *)resource, (void *)wvr->native_color);
   }
}

static void
wildcat_flush_frontbuffer(struct pipe_screen *screen,
                          struct pipe_context *pipe,
                          struct pipe_resource *resource,
                          unsigned level, unsigned layer,
                          void *context_private, unsigned nboxes,
                          struct pipe_box *sub_box)
{
   struct wildcat_vbuf_render *wvr =
      pipe ? wildcat_vbuf_from_pipe(pipe) : NULL;

   if (wvr && resource && !wvr->software_render)
      wildcat_vbuf_freshen_resource(pipe, wvr, resource, level, layer);
   wildcat_orig_flush_frontbuffer(screen, pipe, resource, level, layer,
                                  context_private, nboxes, sub_box);
}

/*
 * The DRI-loader twin of the hook above, and the one that actually runs for
 * DRI3/DRI2 clients: their front flush never reaches the winsys
 * flush_frontbuffer -- the dri frontend calls flush_resource on the front
 * attachment (dri2.c: dri2_flush_frontbuffer) and then has the LOADER copy
 * the client's own buffer into the window (DRI3 CopyArea fake front -> real,
 * DRI2 CopyRegion).  The X server executes that copy through the DDX's
 * shadow-damage upload, painting the buffer's bytes at the WINDOW'S POSITION
 * on the very glass this driver renders to.
 *
 * Measured (docs/12-buffers-and-presentation.md section 12.5): the buffer was
 * only ever as fresh as the last readback fill -- a freshly-created fake
 * front is ZEROED -- so the copy painted black, then one-materialization-old
 * pixels, over the just-rendered band whenever the window overlapped it.
 * Piglit creates every window at (0,0), exactly on the band; the stepped
 * glass samples showed each arm's colours arriving one copy late while a
 * window elsewhere left the band untouched.  Position was the only
 * ingredient; background, expose wait, pointer and DRI3-vs-DRI2 were all
 * eliminated by measurement.
 *
 * Freshening here makes the copy carry the pixels the hardware just drew: at
 * (0,0) it rewrites the band with its own bytes and the window shows the
 * real rendering.  Swaps also arrive here (dri_drawable.c flushes the back
 * attachment), so freshen ONLY a windowed-size framebuffer: a fullscreen
 * swap must not pay a whole-target readback per frame, and the fullscreen
 * glass needs no freshening copy in the first place.
 */
static void
wildcat_flush_resource(struct pipe_context *pipe,
                       struct pipe_resource *resource)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_from_pipe(pipe);

   if (wvr && resource && !wvr->software_render &&
       resource == wvr->native_color) {
      unsigned sw, sh;

      if (wvr->cs.x11_client &&
          wildcat_vbuf_present_snapshot(pipe, wvr, false)) {
         /* The DDX consumes the texture attached to this shared buffer. */
      } else if (wildcat_screen_scanout(wvr->screen, &sw, &sh) &&
          (resource->width0 != sw || resource->height0 != sh ||
           wvr->cs.x11_client))
         wildcat_vbuf_freshen_resource(pipe, wvr, resource, 0, 0);
   }
   if (wvr)
      wildcat_vbuf_disp_note(wvr, resource);
   wvr->fallback_flush_resource(pipe, resource);
}

static void
wildcat_vbuf_destroy(struct vbuf_render *vbr)
{
   struct wildcat_vbuf_render *wvr = wildcat_vbuf_render(vbr);

   /* We took softpipe's place; its stage was never destroyed by draw. */
   if (wvr->fallback_stage)
      wvr->fallback_stage->destroy(wvr->fallback_stage);

   pipe_resource_reference(&wvr->native_color, NULL);
   pipe_resource_reference(&wvr->software_color, NULL);
   pipe_resource_reference(&wvr->disp_flushed[0], NULL);
   pipe_resource_reference(&wvr->disp_flushed[1], NULL);
   pipe_resource_reference(&wvr->native_depth, NULL);
   pipe_resource_reference(&wvr->software_depth, NULL);
   pipe_resource_reference(&wvr->native_stencil, NULL);
   for (unsigned i = 0; i < WILDCAT_SHADOW_CLEAR_SLOTS; i++)
      pipe_resource_reference(&wvr->shadow_color[i].res, NULL);
   wildcat_vbuf_tex_release_all(wvr);
   wildcat_cs_fini(&wvr->cs);
   align_free(wvr->vertex_buffer);
   free(wvr->readback_scratch);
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

   util_call_once(&wc_hwtl_unorm8_once, wc_hwtl_unorm8_init);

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
   wvr->frame_serial = 1;
   wvr->sample_coverage_value = 1.0f;
   /* Never leave these zero: the packer multiplies every texcoord by them,
    * so a zeroed scale would silently collapse the whole image to texel
    * (0,0) -- the exact failure mode the configuration-word bug had. */
   for (unsigned u = 0; u < 2; u++) {
      wvr->tex_s_scale[u] = 1.0f;
      wvr->tex_t_scale[u] = 1.0f;
      wvr->tex_r_scale[u] = 1.0f;
      wvr->tex_s_bias[u] = 0.0f;
      wvr->tex_t_bias[u] = 0.0f;
      wvr->tex_r_bias[u] = 0.0f;
      wvr->texture_unit[u] = u;
   }
   wildcat_cs_init(&wvr->cs, screen->drm_fd, &screen->drm_info,
                   &screen->hidden_lease);
   wvr->cs.snapshots = &screen->snapshots;

   wvr->base.max_indices = WILDCAT_MAX_BATCH_INDICES;
   wvr->base.max_vertex_buffer_bytes =
      WILDCAT_MAX_BATCH_INDICES * 12 * sizeof(float);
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

   /* Wildcat has native width and non-multisample AA line state.  Softpipe
    * installs draw's triangle-emulation AA stage before this backend gets a
    * chance to replace its rasterizer, so explicitly leave both operations to
    * the hardware.  The high threshold matches other native-line backends and
    * keeps every representable GL line width as a line primitive. */
   draw_enable_line_smooth(softpipe->draw, false);
   draw_wide_line_threshold(softpipe->draw, 10000000.0f);

   wvr->fallback_stage = softpipe->vbuf;
   wvr->native_stage = stage;
   draw_set_rasterize_stage(softpipe->draw, stage);

   /* ABI 1.44: see wc_vs_semantics.  softpipe's entry points are the same
    * functions for every context, so one saved pair serves them all. */
   if (!wildcat_orig_create_vs_state) {
      wildcat_orig_create_vs_state = context->create_vs_state;
      wildcat_orig_delete_vs_state = context->delete_vs_state;
   }
   context->create_vs_state = wildcat_create_vs_state;
   context->delete_vs_state = wildcat_delete_vs_state;
   /* The fs_memo flush; see wildcat_delete_fs_state. */
   if (!wildcat_orig_delete_fs_state)
      wildcat_orig_delete_fs_state = context->delete_fs_state;
   context->delete_fs_state = wildcat_delete_fs_state;
   draw_set_render(softpipe->draw, &wvr->base);

   wvr->fallback_texture_map = context->texture_map;
   context->texture_map = wildcat_texture_map;
   context->generate_mipmap = wildcat_generate_mipmap;
   wvr->fallback_blit = context->blit;
   context->blit = wildcat_blit;
   wvr->fallback_flush_resource = context->flush_resource;
   context->flush_resource = wildcat_flush_resource;
   wvr->fallback_flush = context->flush;
   context->flush = wildcat_flush;
   wvr->fallback_clear = context->clear;
   context->clear = wildcat_clear;
   context->accum = wildcat_accum;
   /*
    * Hardware T&L takes the whole draw, so it has to sit above the draw module
    * rather than behind it -- the vbuf_render backend above only ever sees
    * vertices the draw module has already transformed.  A draw the geometry
    * engine cannot take is handed straight back to the saved hook.
    */
   wvr->fallback_draw_vbo = context->draw_vbo;
   context->draw_vbo = wildcat_draw_vbo;
   wvr->fallback_set_framebuffer_state = context->set_framebuffer_state;
   wildcat_fallback_set_framebuffer_state = context->set_framebuffer_state;
   context->set_framebuffer_state = wildcat_set_framebuffer_state;
   /*
    * ABI 1.33: take the polygon stipple away from the draw module and carry it
    * in Cougar register 7 instead.  The hook has to chain rather than replace,
    * because softpipe installed the draw module's own pstipple stage first and
    * that stage is what softpipe uses on every divert -- it is put back around
    * those, so the pattern is never lost, only moved.
    */
   wvr->fallback_set_polygon_stipple = context->set_polygon_stipple;
   context->set_polygon_stipple = wildcat_set_polygon_stipple;
   wvr->fallback_set_sample_coverage = context->set_sample_coverage;
   context->set_sample_coverage = wildcat_set_sample_coverage;
   if (wvr->cs.poly_stipple_supported && wildcat_pstipple_enabled() &&
       softpipe->draw->pipeline.pstipple) {
      wvr->poly_stipple_hw = true;
      draw_enable_poly_stipple(softpipe->draw, false);
   }
   /* See poly_offset_hw.  A kernel without the feature renders without the
    * hardware offset, so the draw module keeps applying it there. */
   if (wvr->cs.polygon_offset_supported) {
      wvr->poly_offset_hw = true;
      draw_enable_poly_offset_fill(softpipe->draw, false);
   }

   /*
    * The screen-level hook beside the context hooks above: freshen the front
    * resource before the window-system copy (wildcat_flush_frontbuffer).  The
    * screen's entry points are shared by every context, so save the original
    * once -- the create_vs_state pattern.
    */
   if (!wildcat_orig_flush_frontbuffer)
      wildcat_orig_flush_frontbuffer = context->screen->flush_frontbuffer;
   context->screen->flush_frontbuffer = wildcat_flush_frontbuffer;


   mesa_logw("wildcat: native draw path installed (mode %d, scanout %ux%u)\n",
             (int)wildcat_native_mode(), screen->scanout_width,
             screen->scanout_height);
}

/*
 * ABI 1.72: packed vertices (docs/09-geometry-engine.md section 9.4.6).
 *
 * All of it lives here, at the end of the file, and wildcat_hwtl_draw sees only
 * the call target above change: its general loop is sensitive to anything that
 * moves it or joins its frame.  Putting the decision and a second call in it
 * cost glwcscene -- which never packs a vertex -- 2-3%, measured interleaved,
 * and so did two 32-bit fields in struct wildcat_cs; neither survived.
 *
 * wc_pack_fast_dispatch is ATTRIBUTE_NOINLINE for the same reason: static with
 * one caller, GCC inlined it into wildcat_hwtl_draw, and that function's
 * general loop then ran ~5 more instructions per vertex (perf stat, glwcscene:
 * 3.43M -> 3.49M user instructions per frame, IPC 0.81 -> 0.77).
 *
 * The payload was reserved for the float layout, which is larger, so a packed
 * one always fits in it; the commit (wildcat_cs_commit_primitive_payload) reads
 * cs->packed for the format word and clears it again.
 */

/*
 * The fast packer's packed form, [s,t,] rgba8, x,y[,z], for a byte colour
 * (col_mode 1 or 2) -- what the vendor's GL_UNSIGNED_BYTE array paths send.
 * The colour word is its four bytes in memory order R G B A: the stream is
 * little-endian, so that is the vendor's a<<24 | b<<16 | g<<8 | r, and RGBA8
 * is a straight copy.
 */
#define WC_PACK_PACKED_VERTEX(RESOLVE)                                      \
   do {                                                                     \
      uint32_t *o = &packed[n * stride];                                    \
      int64_t v64 = (int64_t)(RESOLVE) + f->bias;                           \
      unsigned vi = v64 < 0 ? 0u : (unsigned)v64;                           \
      const uint8_t *cp;                                                    \
      const float *pp;                                                      \
      uint8_t *ob;                                                          \
      if (vi > f->max_index)                                                \
         vi = f->max_index;                                                 \
      if (f->tex_base) {                                                    \
         const float *tp = (const float *)(f->tex_base +                    \
                                           (size_t)vi * f->tex_stride);     \
         wildcat_pack_float(&o[0], tp[0]);                                  \
         wildcat_pack_float(&o[1], tp[1]);                                  \
      }                                                                     \
      cp = f->col_base + (size_t)vi * f->col_stride;                        \
      ob = (uint8_t *)&o[base];                                             \
      if (f->col_mode == 1) {                                               \
         memcpy(ob, cp, 4);                                                 \
      } else {                                                              \
         ob[0] = cp[2]; ob[1] = cp[1]; ob[2] = cp[0]; ob[3] = cp[3];        \
      }                                                                     \
      pp = (const float *)(f->pos_base + (size_t)vi * f->pos_stride);       \
      wildcat_pack_float(&o[base + 1], pp[0]);                              \
      wildcat_pack_float(&o[base + 2], pp[1]);                              \
      if (!xy)                                                              \
         wildcat_pack_float(&o[base + 3], f->pos_2d ? 0.0f : pp[2]);        \
      n++;                                                                  \
   } while (0)

static void
wc_pack_fast_packed_triangles(const struct wc_pack_fast *f, uint32_t layout,
                              enum mesa_prim mode, uint32_t *packed,
                              unsigned first_tri, unsigned ntris)
{
   const unsigned base = f->tex_base ? 2u : 0u;
   const bool xy = (layout & WILDCAT_CS_PACKED_XY) != 0;
   const unsigned stride = base + (xy ? 3u : 4u);
   const unsigned start = f->start;
   unsigned n = 0, t;

   switch (f->index_size) {
   case 0:
      for (t = 0; t < ntris; t++) {
         unsigned seq[3], c;
         wc_hwtl_triangle(mode, first_tri + t, seq);
         for (c = 0; c < 3; c++)
            WC_PACK_PACKED_VERTEX(start + seq[c]);
      }
      break;
   case 1: {
      const uint8_t *idx = f->idx;
      for (t = 0; t < ntris; t++) {
         unsigned seq[3], c;
         wc_hwtl_triangle(mode, first_tri + t, seq);
         for (c = 0; c < 3; c++)
            WC_PACK_PACKED_VERTEX(idx[start + seq[c]]);
      }
      break;
   }
   case 2: {
      const uint16_t *idx = f->idx;
      for (t = 0; t < ntris; t++) {
         unsigned seq[3], c;
         wc_hwtl_triangle(mode, first_tri + t, seq);
         for (c = 0; c < 3; c++)
            WC_PACK_PACKED_VERTEX(idx[start + seq[c]]);
      }
      break;
   }
   default: {
      const uint32_t *idx = f->idx;
      for (t = 0; t < ntris; t++) {
         unsigned seq[3], c;
         wc_hwtl_triangle(mode, first_tri + t, seq);
         for (c = 0; c < 3; c++)
            WC_PACK_PACKED_VERTEX(idx[start + seq[c]]);
      }
      break;
   }
   }
}

#undef WC_PACK_PACKED_VERTEX

/* Which layout a fast-packer draw takes: 0 for the float one, which a constant
 * or float colour keeps -- one byte per channel would round it. */
static uint32_t
wc_pack_fast_packed_layout(const struct wildcat_vbuf_render *wvr,
                           const struct wc_pack_fast *f)
{
   if ((f->col_mode != 1 && f->col_mode != 2) || f->tex2_base || f->flat_shade ||
       !wildcat_cs_packed_ok(&wvr->cs))
      return 0;
   return WILDCAT_CS_PACKED_COLOR |
          (f->pos_2d && wvr->cs.packed_vertex_level >= 2 ?
           WILDCAT_CS_PACKED_XY : 0u);
}

static ATTRIBUTE_NOINLINE void
wc_pack_fast_dispatch(const struct wc_pack_fast *f, enum mesa_prim mode,
                      uint32_t *packed, unsigned first_tri, unsigned ntris)
{
   struct wildcat_vbuf_render *wvr =
      container_of((struct wc_pack_fast *)f, struct wildcat_vbuf_render,
                   pack_fast_state);
   uint32_t layout = wc_pack_fast_packed_layout(wvr, f);

   if (layout) {
      wvr->cs.packed = layout;
      wc_pack_fast_packed_triangles(f, layout, mode, packed, first_tri, ntris);
      wildcat_drops.pack_packed_triangles += ntris;
   } else if (f->flat_shade) {
      wc_pack_fast_triangles_flat(f, mode, packed, first_tri, ntris);
   } else {
      wc_pack_fast_triangles(f, mode, packed, first_tri, ntris);
   }
}
