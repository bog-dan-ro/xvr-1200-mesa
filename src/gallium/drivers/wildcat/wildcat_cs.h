/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#ifndef WILDCAT_CS_H
#define WILDCAT_CS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "util/simple_mtx.h"

#include <wildcat_drm.h>

#include "wildcat_3d_client.h"

/*
 * A lighting state holds WC3C_MAX_LIGHTS (32) light slots, about 3 KiB, of
 * which a draw uses `count`, and every reader stops at `count`:
 * wc3c_emit_lighting_state_fogged, wildcat_cs_lit_complex and
 * wildcat_vbuf_lighting_position_free.  Clearing and copying the whole
 * struct on every lit draw was 5.6% of planet_asteroid_belt_bench's cycles
 * (perf, 2026-11-07), so these two touch everything EXCEPT the slots past
 * `count`; wildcat_vbuf_read_lighting clears each slot as it allocates it.
 */
#define WILDCAT_LIGHTING_TAIL                                          \
   (offsetof(struct wc3c_lighting_state, lights) +                     \
    sizeof(((const struct wc3c_lighting_state *)0)->lights))

static inline void
wildcat_lighting_clear(struct wc3c_lighting_state *l)
{
   memset(l, 0, offsetof(struct wc3c_lighting_state, lights));
   memset((char *)l + WILDCAT_LIGHTING_TAIL, 0,
          sizeof(*l) - WILDCAT_LIGHTING_TAIL);
}

static inline void
wildcat_lighting_copy(struct wc3c_lighting_state *dst,
                      const struct wc3c_lighting_state *src)
{
   const unsigned count = src->count < WC3C_MAX_LIGHTS ? src->count :
                                                         WC3C_MAX_LIGHTS;

   memcpy(dst, src, offsetof(struct wc3c_lighting_state, lights));
   memcpy(dst->lights, src->lights, count * sizeof(src->lights[0]));
   memcpy((char *)dst + WILDCAT_LIGHTING_TAIL,
          (const char *)src + WILDCAT_LIGHTING_TAIL,
          sizeof(*dst) - WILDCAT_LIGHTING_TAIL);
}

/*
 * Client command stream: the wildcat_3d_client.h emitter plus the GEM buffer
 * object control path and the DRM_IOCTL_WILDCAT_SUBMIT plumbing.
 *
 * The kernel caps one DRAW at WC_SUBMIT_MAX_WORDS (a ring slot minus its own
 * privileged prefix, currently ~63k words) and at
 * DRM_WILDCAT_SUBMIT_MAX_ENTRIES typed entries.  WILDCAT_CS_MAX_WORDS stays
 * well inside both so the stream can use a single fixed allocation.
 */
#define WILDCAT_CS_MAX_WORDS 32768u

/*
 * The default command source is `words`, encoded in place at submission.
 * Since ABI 1.28 the kernel copies this user address before returning and
 * DMA reads only the kernel's ring.  Payload words are already little endian;
 * converting just the state/framing avoids a full userspace staging copy.
 * Render-finished waits are independent of this source's lifetime.
 *
 * Both modes retain the arena reservation and reuse waits, preserving the
 * accepted back-pressure.  WILDCAT_CS_INPLACE=0 also copies into that arena
 * for A/B controls.  Its allocation and reuse fences are described below.
 *
 * The staging command buffer is a RING, not a buffer.
 *
 * A single command BO forces a rendezvous with the engine on every submission:
 * the client cannot refill it until the DMA has finished READING it, so it
 * blocks -- 7.6 ms of a 45 ms Quake III frame, one submission per draw.  And
 * nothing else needs that wait.  Every kernel path that has to observe queued
 * draws (CLEAR, SWAP, FINISH, READBACK, every texture op) calls wc_ring_drain()
 * itself, and the DMA ring applies its own backpressure when the engine falls
 * behind.  The client's only real obligation is not to overwrite bytes the DMA
 * has not read yet.
 *
 * So the BO is a circular arena and each submission takes exactly the words it
 * needs from it, with a fence FIFO recording which source-consumed sequence
 * owns which span.  A stall then happens only when the write cursor laps the
 * engine -- with typical Quake III streams of ~1200 words, a 1 MiB arena holds
 * more than a frame's worth, so it essentially never does.
 *
 * A ring of whole BOs was tried first and does not work: every submission needs
 * a full WILDCAT_CS_MAX_WORDS slot, so 1 MiB buys only eight of them, one lap
 * is eight submissions of ~0.05 ms, and 94.8% of submissions still stalled.
 * Sizing the reservation to the actual stream is the whole point.
 *
 * WILDCAT_CS_ARENA_KB=128 shrinks the arena to one maximal stream, which
 * reproduces the old rendezvous for an A/B on a single build.
 */
#define WILDCAT_CS_ARENA_MAX_WORDS (1024u * 1024u / 4u)
#define WILDCAT_CS_FENCES 256u

struct wildcat_cs_fence {
   uint64_t end;		/* monotonic word position just past the span */
   uint64_t seq;		/* its source-consumed sequence */
};

/* Contexts created from one pipe_screen use the same drm_file.  The kernel
 * has one hidden-draw table entry per file, so its ioctl lease must survive
 * until the last context using that file releases it. */
struct wildcat_hidden_lease {
   simple_mtx_t mutex;
   unsigned refs;
   bool exclusive;
   /* ABI 1.119: another file already held the hidden image when this one
    * joined, so the shared band is not ours alone. Valid while refs != 0. */
   bool contended;
};

/*
 * ABI 1.66 snapshots: one texture per window-system buffer this file
 * presents, which the engine fills with the finished frame (SNAPSHOT COPY) and
 * a compositor samples in place (SNAPSHOT BIND).  Every context of a screen
 * shares the screen's drm_file, so the table is the screen's too; a slot lives
 * exactly as long as its resource (wildcat_snapshots_release from
 * resource_destroy).  The kernel keeps a freed snapshot alive for as long as
 * any other file still holds the buffer.
 */
#define WILDCAT_SNAPSHOT_SLOTS 16

struct wildcat_snapshot_slot {
   const void *res;        /* the pipe_resource, unreferenced; NULL = free */
   uint32_t gem_handle;
   uint32_t address;
   uint32_t width, height; /* the power-of-two texture */
};

struct wildcat_snapshots {
   simple_mtx_t mutex;
   unsigned used;          /* a hint read without the lock; see release */
   uint32_t tex_req_size;  /* what TEX_FREE declares; see wildcat_cs_tex_req_size */
   struct wildcat_snapshot_slot slot[WILDCAT_SNAPSHOT_SLOTS];
};

/*
 * The per-draw state memo (wildcat_cs_begin).  The core block -- transform,
 * viewport, clip/cull, raster, vertex modes: ~24 typed entries and ~100 words
 * a draw -- depends only on these inputs; when they match what this batch
 * already emitted, the core block is skipped and only the texture-to-end
 * sections go out (or nothing, when the texture and fragment state match
 * too).  The kernel validator carries state across a batch and checks a
 * primitive against it, so a primitive may follow another draw's sections;
 * the rare blocks (MSAA, polygon offset, stipple, lighting, clip planes,
 * texgen, n-gons) always take the full emission.  Rebuilt at every fresh
 * submission.
 */
struct wildcat_cs_core_key {
   uint32_t width, height, execute_function, stream_tex_bits;
   bool transform_valid, modelview_valid, texgen_enabled;
   float transform[16], modelview[16];
   struct wc3c_cull_state cull;
   struct wc3c_primitive_raster_state primitive_raster;
};

struct wildcat_cs {
   int drm_fd;
   bool depth_supported;
   bool blend_supported;
   bool dest_alpha_supported;
   bool texture_supported;
   bool texture_targets_supported;
   /* ABI 1.67: TEX_UPLOAD of a band of rows (struct drm_wildcat_texture's y
    * and rows).  It also decides the struct size a texture request declares:
    * an older kernel accepts only the size it was built with. */
   bool tex_rows_supported;
   /* ABI 1.70: TEX_UPLOAD of a rectangle, from rows `stride` bytes apart. */
   bool tex_rect_supported;
   bool tex_level_bank_supported;	/* ABI 1.54: ALLOC takes the mip level */
   bool rgba_vertices;
   bool points_lines_supported;
   /*
    * ABI 1.72 (DRM_WILDCAT_FEATURE_PACKED_VERTEX).  `packed_vertex_level` is
    * what this client may use -- 0 none, 1 the one-word colour, 2 also the xy
    * position; WILDCAT_PACKED_VERTEX caps it -- and `packed` is the layout of
    * the triangle list being built: WILDCAT_CS_PACKED_COLOR, plus
    * WILDCAT_CS_PACKED_XY.  The fast packer sets it for the primitive it packs
    * once wildcat_cs_packed_ok() agrees, and committing that primitive (or
    * the next wildcat_cs_begin) clears it; 0 is the float layouts.  See
    * docs/09-geometry-engine.md section 9.4.6.
    *
    * Bytes, in the hole after points_lines_supported, ON PURPOSE: two 32-bit
    * fields here moved everything below by 8 bytes and cost glwcscene 2.5-3%,
    * measured interleaved, though it never packs a vertex.
    */
   uint8_t packed_vertex_level;
   uint8_t packed;
   struct wc3c_primitive_raster_state primitive_raster;

   /*
    * Texture unit 0.  `texture.enabled` drives the whole textured path: the
    * target-sized ST/STR vertex layout, the sampler bind block and the shared
    * geometry/vertex mode bits.
    *
    * Which texture-memory allocation the sampler points at is
    * `texture.address`, and since ABI 1.15 several allocations can be live at
    * once, so this layer no longer owns "the" texture.  The resident set and
    * its eviction policy live in wildcat_vbuf.c, which is the layer that knows
    * a pipe_resource from a texel.
    */
   struct wc3c_texture_state texture;
   /*
    * Texture unit 1 (ABI 1.24).  Enabled only together with unit 0, only for a
    * 2D target on both, and only for triangle lists -- every other combination
    * the kernel refuses outright, so wildcat_cs_begin refuses it here rather
    * than losing a whole submission to -EINVAL.
    *
    * The unit index IS the Cougar index (C3TexSetMasks' allocMask = 1 << unit,
    * routed 0x5c000001 / 0x5c000002), so this is not a second slot in a pool: it
    * is the other half of the chip sampling its own image.
    */
   struct wc3c_texture_state texture1;
   /* Polygon offset; prev_armed tracks the persistent Cougar register 7. */
   struct wc3c_polygon_offset_state poly_offset;
   bool polygon_offset_supported;
   /*
    * ABI 1.33: the 32x32 polygon stipple, in wire form.  It shares Cougar
    * register 7 with the offset above, so its block is emitted AFTER that one
    * and composes both fields; prev_enabled tracks the same persistent
    * register.
    */
   struct wc3c_polygon_stipple_state poly_stipple;
   bool poly_stipple_supported;
   bool polygon_smooth_supported;

   /*
    * Hardware transform and cull (ABI 1.16).
    *
    * `transform_valid` says the next state block carries `transform` instead of
    * the identity, i.e. the client is submitting object-space positions and
    * letting the geometry engine transform, divide and viewport-map them.
    * `cull` selects the execution function as well as the three cull packets,
    * so both must be set before wildcat_cs_begin.
    */
   bool hwtl_supported;
   bool transform_valid;
   float transform[16];
   /*
    * ABI 1.32: the modelview on its own, which eye-space fog needs alongside
    * the combined transform.  Set only for a fogged draw whose vertex program
    * the reader recognised -- the kernel enforces the pairing with fog, so
    * these two must be armed and cleared together.
    */
   bool modelview_valid;
   float modelview[16];
   struct wc3c_cull_state cull;
   /* ABI 1.42: user clip planes, in the space the caller chose for Tomcat. */
   struct wc3c_clip_state clip;
   bool user_clip_supported;
   /*
    * ABI 1.43: glPolygonMode LINE/POINT on the geometry engine.  The modes
    * themselves live in `cull` (they share its facing convention); this is
    * only whether the kernel takes the non-FILL vertex-mode words.
    */
   bool polygon_mode_supported;
   /*
    * ABI 1.44: fixed-function lighting.  `lighting` is the frame's state
    * (lights in object space, raw colours, the material); `normals` says the
    * primitive layout carries a normal, which is exactly "lighting.enabled"
    * at begin time and is what the payload sizing reads.
    */
   struct wc3c_lighting_state lighting;
   bool lighting_supported;
   bool lighting_complex_supported;	/* ABI 1.48: routine 0x20's lit forms */
   bool normals;
   /*
    * ABI 1.50: sphere/normal/reflection texgen on the geometry engine.
    * `codes` is the packed register-110..113 word set (see
    * wc3c_texture_state.texgen_codes); the emitter mirrors it into the
    * texture state at begin.  `normal_matrix` is the modelview
    * inverse-transpose in plain ROW-MAJOR order, GL_RESCALE_NORMAL already
    * folded in (the emitter applies the vendors' scrambled word order);
    * `modelview` is the real modelview in stream order, the engine's source
    * for the per-vertex eye vector.  A texgen draw carries the normal in the
    * ABI 1.48 STR3+colour+N3+XYZ layout, unlit.
    *
    * ABI 1.80: `planes` are the GL_OBJECT_LINEAR rows (S, T, R, Q) for the
    * codes that are WC3C_TEXGEN_OBJECT, and `matrix` the unit-0 texture
    * matrix in register order (row-major), live when `matrix_live`.  A live
    * matrix is texgen state on its own (`codes` may then be 0).
    */
   bool texgen_supported;
   bool linear_texgen_supported;
   /* ABI 1.81: fog beside unlit texgen (DRM_WILDCAT_FEATURE2_TEXGEN_FOG). */
   bool texgen_fog_supported;
   /* ABI 1.82: 4x multisampling beside unlit texgen
    * (DRM_WILDCAT_FEATURE2_TEXGEN_MSAA). */
   bool texgen_msaa_supported;
   /* ABI 1.83: user clip planes beside unlit texgen
    * (DRM_WILDCAT_FEATURE2_TEXGEN_CLIP). */
   bool texgen_clip_supported;
   /* ABI 1.84: lit filled quads and quad strips
    * (DRM_WILDCAT_FEATURE2_LIT_NGON). */
   bool lit_ngon_supported;
   /* ABI 1.85: texgen beside filled quads and quad strips
    * (DRM_WILDCAT_FEATURE2_TEXGEN_NGON). */
   bool texgen_ngon_supported;
   /* ABI 1.86: a 3D/cube target beside filled quads and quad strips
    * (DRM_WILDCAT_FEATURE2_TARGET_NGON). */
   bool target_ngon_supported;
   /* ABI 1.87: 4x multisampling beside filled quads and quad strips
    * (DRM_WILDCAT_FEATURE2_MSAA_NGON). */
   bool msaa_ngon_supported;
   /* ABI 1.88: user clip planes beside filled quads and quad strips
    * (DRM_WILDCAT_FEATURE2_CLIP_NGON). */
   bool clip_ngon_supported;
   /* ABI 1.89: differing polygon modes on quads, quad strips and polygons
    * (DRM_WILDCAT_FEATURE2_NGON_FACES). */
   bool ngon_faces_supported;
   /* ABI 1.90: two texture units on filled quads and quad strips, the
    * per-attribute stream under the class's header
    * (DRM_WILDCAT_FEATURE2_TWO_UNIT_NGON). */
   bool two_unit_ngon_supported;
   /* ABI 1.91: texgen on either unit of a two-unit draw
    * (DRM_WILDCAT_FEATURE2_TWO_UNIT_TEXGEN). */
   bool two_unit_texgen_supported;
   /* ABI 1.92: the native texel formats in the texture ioctl
    * (DRM_WILDCAT_FEATURE2_TEXEL_FORMATS). */
   bool texel_formats_supported;
   /* ABI 1.93: GL_COMBINE stage words (DRM_WILDCAT_FEATURE2_TEXENV_COMBINE). */
   bool texenv_combine_supported;
   /* ABI 1.94: a mip chain on each of two units
    * (DRM_WILDCAT_FEATURE2_TWO_UNIT_MIPMAP). */
   bool two_unit_mipmap_supported;
   /* ABI 1.95: a mip chain on a 3D texture (DRM_WILDCAT_FEATURE2_MIPMAP_3D). */
   bool mipmap_3d_supported;
   /* ABI 1.96: the LOD bias in the target-mode word
    * (DRM_WILDCAT_FEATURE2_LOD_BIAS). */
   bool lod_bias_supported;
   /* ABI 1.97: TEXCOPY from the caller's own target
    * (DRM_WILDCAT_FEATURE2_TEXCOPY_TARGET). */
   bool texcopy_target_supported;
   /* ABI 1.98: TEX_READBACK can receive a full 2048x2048 RGBA8 map. */
   bool tex_readback_large_supported;
   /* ABI 1.99: mirrored RGBA8 level-chain generation by opcode 0x57. */
   bool mipmap_generate_supported;
   /* ABI 1.108: triangle strips and fans under their own begin headers on
    * the plain layout (DRM_WILDCAT_FEATURE2_TRI_STRIP_FAN). */
   bool strip_fan_supported;
   /* ABI 1.109: line strips and loops under their own begin headers, with
    * the lines' routine (DRM_WILDCAT_FEATURE2_LINE_STRIP_LOOP). */
   bool line_strip_loop_supported;
   /* ABI 1.110: the edge-flagged non-FILL polygon
    * (DRM_WILDCAT_FEATURE2_POLYGON_EDGE). */
   bool polygon_edge_supported;
   struct {
      bool enabled;
      bool matrix_live;
      /* ABI 1.91: the hardware unit that generates (1 only beside a
       * second unit). */
      unsigned unit;
      uint32_t codes;
      float normal_matrix[9];
      float modelview[16];
      float planes[4][4];
      float matrix[16];
   } texgen;
   /*
    * ABI 1.51: the native n-gon draw for the next begin -- 0 for none, else
    * WC3C_CMD_PRIM_QUADS / _QUAD_STRIP / _POLYGON.  Held to the
    * wc3dngon-measured contract at begin: non-FILL same-face polygon modes,
    * untextured, unlit, unfogged; the whole primitive is emitted as ONE
    * packet with the class's vendor begin header, and the non-FILL polygon
    * runs routine 0x25 as the whole-submission table image.
    */
   bool ngon_supported;
   uint32_t ngon;
   /*
    * A FILLED draw's native class (WC3C_CMD_PRIM_QUADS or _QUAD_STRIP, 0 for
    * a triangle list): the vendor's begin header for the plain layout, with
    * the triangles' routine -- __TC3FillVertexExecAddressTable@001399ba
    * gives quads and quad strips the triangles' execution word in every
    * state.  Set around the commit of one payload; never in the packed
    * layout.  ABI 1.108 adds WC3C_CMD_PRIM_TRIANGLE_STRIP / _FAN, which
    * the same table also gives the triangles' word; those are held to the
    * plain unlit layout without texgen, two units, clipping or
    * multisampling.  ABI 1.109: WC3C_CMD_PRIM_LINE_STRIP / _LINE_LOOP on a
    * lines draw (primitive_raster.primitive LINES), single-sampled.
    */
   uint32_t prim_class;
   /* The state memo (struct wildcat_cs_core_key above). */
   struct wildcat_cs_core_key memo_core;
   struct wc3c_texture_state memo_texture, memo_texture1;
   struct wc3c_fragment_state memo_fragment;
   bool memo_logicop_prev, memo_fog_active;
   bool memo_valid;
   /* Consecutive full emissions in this batch; past WILDCAT_CS_MEMO_STREAK the
    * memo stands down until the next batch (a client whose core state moves
    * on every draw -- matrix, one transform per glyph -- pays nothing). */
   uint32_t memo_full_streak;
   uint32_t begin_full, begin_partial, begin_skipped;
   /* ABI 1.52: the kernel takes separate specular's four words. */
   bool separate_specular_supported;
   /* ABI 1.53: fog with two texture units (register 50 = 0x88). */
   bool two_unit_fog_supported;
   /* ABI 1.74: fog beside lighting -- the fog frame, the modelview and the
    * lit light function on one primitive (DRM_WILDCAT_FEATURE_LIT_FOG). */
   bool lit_fog_supported;
   /* ABI 1.75: GL_FLAT on the Cougar, geometry-mode bit 0
    * (DRM_WILDCAT_FEATURE_FLAT_SHADE). */
   bool flat_shade_supported;
   /* ABI 1.76: up to 32 lights (DRM_WILDCAT_FEATURE_LIGHTS_32); 8 before. */
   /* ABI 1.77: lighting beside texgen (DRM_WILDCAT_FEATURE_LIT_TEXGEN). */
   bool lit_texgen_supported;
   /* ABI 1.78: point smoothing under a GL_POINT face
    * (DRM_WILDCAT_FEATURE_SMOOTH_POINT_FACE). */
   bool smooth_point_face_supported;
   /* ABI 1.79: one 2D unit may carry the projective (s, t, r, q) layout
    * (DRM_WILDCAT_FEATURE_PROJECTIVE_TEXCOORD); `projective` is this
    * batch's choice (wildcat_cs_set_projective). */
   bool projective_supported;
   bool projective;
   /*
    * Set by wildcat_cs_begin when it returned -1 because it refuses the
    * state combination -- before anything was emitted -- as opposed to a
    * failed submission.  The caller can then hand the draw to another path
    * instead of losing it.
    */
   bool begin_refused;
   bool lights32_supported;
   bool readback_supported;
   bool front_readback_supported;
   /* ABI 1.45: DRM_IOCTL_WILDCAT_COPY, the native in-framebuffer copy. */
   bool copy_supported;
   bool copy_zoom_supported;	/* ABI 1.49: s12.19 zoom on the engine copy */
   /* ABI 1.47: SUBMIT_SWAP queues the flip; its sequence publishes at the
    * present, so the client must not wait it for pacing. */
   bool async_swap_supported;
   /* ABI 1.63: render-node end-of-frame is distinct from generic FINISH. */
   bool frame_submit_supported;
   bool depth_readback_supported;
   bool scissor_supported;
   /* ABI 1.31: hardware fog, untextured. */
   bool fog_supported;
   /* ABI 1.37: the same fog state with exactly one ordinary 2D texture. */
   bool textured_fog_supported;
   /* ABI 1.41: fog beside one 3D or cube-map texture (FOG_TEXTURE_TARGETS). */
   bool fog_texture_targets_supported;
   /*
    * ABI 1.34: colour logic operations and the stencil test.
    *
    * `logicop_prev` is the persistent-register tracker CG_DLCTRL needs -- the
    * ROP has no enable bit, so it stays latched and the frame that turns logic
    * op off has to say so once.  Same shape as poly_stipple.prev_enabled.
    */
   bool logicop_supported;
   bool logicop_prev;
   bool stencil_supported;
   /* ABI 1.35: the texture stage's environment-colour register may carry a
    * value, and the three GL_BLEND combine triples that read it are accepted.
    * Without it both must stay at the pre-1.35 zero or the kernel refuses the
    * whole submission. */
   bool texenv_color_supported;
   /* ABI 1.68: the kernel accepts the GL_ADD environment triples. */
   bool texenv_add_supported;
   bool texenv_decal_supported;
   /* ABI 1.69: DRM_IOCTL_WILDCAT_ZS_WRITE, host depth into the depth plane. */
   bool zs_write_supported;
   bool stencil_write_supported;
   /*
    * Whether the kernel can read the hardware stencil planes back.  Without it
    * the software shadow can never be refreshed, so a stencil draw could only
    * ever be half-correct; with it, stencil rides depth's ownership machinery.
    */
   bool stencil_readback_supported;
   /*
    * Fog is armed in the live state.  The execution routine and the packed
    * vertex selector both key off "texture OR fog", so the primitive
    * emitter has to know, not just the fragment emitter.
    */
   bool fog_active;
   /* Largest TEX_UPLOAD texel payload the kernel will take, from
    * drm_wildcat_get_info.  Not a constant: it is the size of the kernel's
    * DMA bounce buffer and it has already changed once. */
   uint32_t max_texture_bytes;
   /* Per-client double buffering (ABI 1.14). */
   bool double_buffer_supported;
   bool double_buffered;
   bool x11_client;
   bool x11_granted;
   bool x11_suspended;
   /* ABI 1.120: the kernel's modeset counter as of the last query (0 on a
    * kernel without it), and whether it moved since the caller last looked. */
   uint32_t mode_serial;
   bool mode_changed;
   bool x11_private_supported;
   /* ABI 1.119: a registered X11 client can bind an independent target in
    * the kernel's extent allocator. */
   bool x11_independent_supported;
   /* WILDCAT_X11_INDEPENDENT_TARGETS=2: every windowed client takes its own
    * target, not only the second holder of the hidden image (diagnostic). */
   bool x11_independent_always;
   bool warned_double_buffer;
   /* Frames (swaps) this context has seen, and how many distinct frames
    * a hidden-image request was refused in, running (wildcat_cs_set_hidden_draw). */
   uint64_t frame_count;
   uint64_t hidden_refused_frame;
   unsigned hidden_refused_frames;
   /* ABI 1.55 hidden draw: a windowed drawable's band lives in the hidden
    * image (double-buffered at the kernel, IMAGE0 displayed and never
    * swapped).  Orthogonal to `double_buffered`, which stays false: every
    * windowed rule in wildcat_vbuf.c (freshen, checkpoint, sibling reads)
    * is a single-glass rule and keeps applying; only the image moved. */
   bool hidden_draw_supported;
   bool hidden_draw;
   struct wildcat_hidden_lease *hidden_lease;
   /* ABI 1.66: DRM_IOCTL_WILDCAT_SNAPSHOT, and the screen's slot table. */
   bool snapshot_supported;
   bool snapshot_damage_supported;
   struct wildcat_snapshots *snapshots;
   /* Native-window multisample store/resolver ownership. */
   bool msaa_supported;
   bool msaa8_supported;
   bool msaa16_supported;
   bool msaa_active;
   bool warned_msaa;
   uint32_t msaa_samples;
   uint32_t msctrl;
   /* ABI 1.40 typed accumulation operations. */
   bool accum_supported;
   bool warned_accum;
   uint32_t accum_cookie;
   /* ABI 1.36: one file-owned explicit colour target.  Dimensions are kept
    * here because every viewport/readback decision must agree with the exact
    * target the kernel selected, not merely with the current Gallium surface. */
   bool offscreen_target_supported;
   bool offscreen_target;
   /*
    * ABI 1.111: binding an offscreen target keeps this file's display
    * buffering -- the exclusive owner stays the owner and keeps its drawn
    * image, a hidden-image holder keeps its lease -- so an FBO excursion no
    * longer gives either up first.  docs/12-buffers-and-presentation.md
    * section 12.3.8.
    */
   bool keep_buffering_supported;
   /*
    * ABI 1.112: as the exclusive double-buffered owner this file's display
    * draws may go to the displayed image (GL_FRONT) instead of the drawn one
    * (TARGET_DISPLAY_IMAGE), and a read may name either image absolutely
    * (READBACK_FRONT/BACK).  draw_front mirrors what was last asked; the
    * kernel applies it only while this file owns exclusive double buffering.
    */
   bool front_image_supported;
   bool draw_front;
   uint32_t target_width;
   uint32_t target_height;
   /*
    * ABI 1.57/1.58: the same explicit colour target, reached the other way.
    *
    * A render node cannot use DRM_IOCTL_WILDCAT_TARGET -- it is DRM_AUTH, and
    * a Wayland client has no way to be authenticated since Mesa removed
    * wl_drm.  It uses the cookie interface instead: CREATE an owned target
    * object, BIND it, and the kernel's ownership gate then lets that file, and
    * only that file, draw into it.  Same hardware target underneath; different
    * door, because the render-node door is the only one a client can open.
    */
   bool render_node;
   bool render_target_supported;
   bool independent_render_targets;
   /* ABI 1.60: a producer's render target can be copied into one of this
    * file's textures by the engine, instead of being read back and uploaded. */
   bool texcopy_supported;
   /* ABI 1.64: live TEXCOPY is accepted only while SUBMIT_FRAME proves that
    * the named object still describes the completed private target. */
   bool stable_texcopy_supported;
   /*
    * The kernel dropped our target binding and the object has to be bound
    * again.  The OBJECT survives -- the cookie is still ours -- so this is a
    * re-BIND, not a re-create; see the EBUSY recovery in wildcat_cs_submit().
    */
   bool render_target_rebind;
   /* Non-zero while a scanout lease owns an independently persistent hardware
    * frame: only then may the producer omit its CPU-readable staging copy. */
   uint32_t target_copied;
   uint32_t render_target_cookie;
   /* Bytes of texture memory the kernel will hand out (ABI 1.15); 0 means the
    * kernel is older and only one texture can be live, at address 0. */
   uint64_t tex_pool_bytes;
   bool multi_texture_supported;
   /*
    * Two texture units in one pass (ABI 1.24) AND the per-attribute stream that
    * feeds them independent coordinates (ABI 1.25).  Both are required together:
    * 1.24 alone can bind two units but hands them one coordinate set, which is a
    * different picture from what any two-sampler program asks for.
    */
   bool two_unit_supported;
   /* ABI 1.30: the four constant colour/alpha blend factors and their
    * 0x63000800 blend-colour register. */
   bool blend_constant_supported;
   /*
    * ABI 1.27: two units WITH backface culling.  Execution routine 0x22 plus the
    * 0xc6 per-face cull function; a 1.26 kernel pins the non-culling routine and
    * refuses the submission, so a two-unit draw that culls goes to the draw
    * module there instead.
    */
   bool two_unit_cull_supported;

   /*
    * Vertex staging for the per-attribute stream, and the reason it exists.
    *
    * The packed layouts let the caller pack straight into the future payload
    * (wildcat_cs_primitive_payload), and wc3c_emit_primitive_iva then skips its
    * memcpy because the bytes are already where they belong -- worth 17% of a
    * frame once.  The per-attribute emitter CANNOT do that: it writes a command
    * word before every attribute, so the floats are not contiguous in the
    * stream.  So two units stage here and pay one copy of 10-11 floats per
    * vertex, which docs/11-textures.md section 11.11
    * section 10b measured as affordable against halving the fragment count.
    *
    * Sized for the largest primitive the hardware takes in the widest layout:
    * [s0,t0,s1,t1,r,g,b,a,nx,ny,nz,x,y,z] (ABI 1.91: texgen's normal).
    */
   float attr_scratch[WC3C_MAX_PRIM_TRI_VERTICES *
		      (WC3C_ST2_RGBA_FLOATS_PER_VERTEX + 3)];

   uint32_t words[WILDCAT_CS_MAX_WORDS];
   struct wc3c_entry entries[WC3C_MAX_ENTRIES];
   struct wc3c_stream stream;
   /* Kernel-shaped copy of `entries`, built at submit time.  It lives here
    * rather than on the stack because the ABI 1.23 table is 16 KiB. */
   struct drm_wildcat_cmd_entry submit_entries[WC3C_MAX_ENTRIES];

   /*
    * Cross-call batching (ABI 1.23).
    *
    * `batching` says wildcat_cs_begin may APPEND another complete state block
    * to a stream that already holds committed primitives, so one submission
    * carries many GL draws.  `stream_open` means exactly that: committed,
    * un-submitted primitives are present.  Every path that must observe those
    * primitives -- FINISH, SWAP, CLEAR, READBACK, every texture operation --
    * flushes first, so the batch is invisible to the rest of the driver.
    *
    * A pre-1.23 kernel accepts only WC3C_MAX_ENTRIES_ABI_1_22 typed entries,
    * which is one state block plus its primitives, so batching is simply off
    * there and `entry_budget` clamps the stream.
    */
   bool batching;
   bool stream_open;
   unsigned batch_draws;
   /*
    * Texture vertex-mode field the CURRENT stream has established, i.e. what
    * the kernel's per-submission validator believes is bound right now.  An
    * appended state block's vertex-mode packet must declare exactly this, not
    * the fresh-context zero; see wc3c_emit_default_state_cull_live.  Reset with
    * the stream, because the validator resets with the submission.
    */
   uint32_t stream_tex_bits;
   /* Kernel execute-table image required by every primitive in this batch.
    * A transition cuts the batch before a differently indexed primitive. */
   uint32_t stream_execute_function;

   /* Circular pacing arena; WILDCAT_CS_INPLACE=0 also stages words here. */
   uint32_t bo_handle;
   /* True when it is a wildcat GEM object rather than a KMS dumb buffer: a
    * render node cannot call CREATE_DUMB, so it closes with GEM_CLOSE. */
   bool bo_is_gem;
   uint32_t bo_words;		/* arena capacity in words */
   void *bo_map;
   uint64_t bo_map_size;
   uint64_t cmd_written;	/* monotonic word cursor */
   struct wildcat_cs_fence fence[WILDCAT_CS_FENCES];
   unsigned fence_head;		/* next free slot */
   unsigned fence_count;
   /* Times a submission had to wait because the write cursor lapped the
    * engine.  Nonzero means the arena is too small for this workload. */
   unsigned bo_stalls;

   /* Latest sequences returned by the kernel, for diagnostics. */
   uint64_t last_draw_seq;
   uint64_t last_render_seq;

   /* Submission accounting: how many DRAW ioctls actually went out, and why
    * the batch was cut.  These are what say whether batching is working. */
   unsigned submit_count;
   unsigned batch_full_entries;
   unsigned batch_full_words;
   unsigned batch_boundary;
   unsigned batch_draws_max;
   /* Wall time inside the DRAW submit ioctl and its wait.  Owned here because
    * batching moves the submission away from the draw that caused it. */
   int64_t submit_ns;

   /* Work has been submitted whose fragments have not been drained yet. */
   bool render_pending;
   /* ABI 1.115; use the alignment gap before the timers, preserving offsets. */
   bool position4_supported;

   /* SWAP split into its two ioctls; see wildcat_cs_swap. */
   int64_t swap_ioctl_t0;
   int64_t swap_submit_ns;
   int64_t swap_wait_ns;
   unsigned swap_count;

   /* Texture memory this file holds, in 2048-byte allocator blocks, now and
    * at most; see wildcat_cs_tex_alloc. */
   uint64_t tex_blocks_live;
   uint64_t tex_blocks_peak;
};

/*
 * Size of the surface the first active CRTC is scanning out.  That surface is
 * what the kernel binds as the 3D render target, so the client does not choose
 * it — it has to ask.  Returns false when no CRTC has a valid mode, which is
 * the normal state before anything has done a modeset.
 */
bool wildcat_cs_query_scanout(int drm_fd, unsigned *width, unsigned *height);

void wildcat_cs_init(struct wildcat_cs *cs, int drm_fd,
                     const struct drm_wildcat_get_info *info,
                     struct wildcat_hidden_lease *hidden_lease);
void wildcat_cs_fini(struct wildcat_cs *cs);

/* Reset the stream and emit the shared state block for a `width`x`height`
 * target, followed by the effective combined fragment state on ABI 1.6.
 * Pre-1.6 kernels retain the depth-only ABI 1.5 path and reject effective
 * blend/alpha state.  Returns 0 on success. */
int wildcat_cs_begin(struct wildcat_cs *cs, uint32_t width, uint32_t height,
                     const struct wc3c_fragment_state *fragment);

/* Select the primitive and its fixed-function point/line raster state before
 * wildcat_cs_begin.  Triangle state keeps the pre-1.18 stream byte-identical. */
void wildcat_cs_set_primitive_raster(
   struct wildcat_cs *cs, const struct wc3c_primitive_raster_state *raster);

/*
 * Direct host-order primitive payload construction.
 *
 * `wildcat_cs_triangle_payload` returns the future payload region without
 * advancing the stream, so a failed vertex fetch leaves no half-open entry.
 * Fill exactly the active layout's words for `n_vertices`, then call
 * `wildcat_cs_commit_triangle_payload` with the same count.  The commit emits
 * the ordinary framing around those bytes and deliberately performs no copy.
 */
uint32_t *wildcat_cs_triangle_payload(struct wildcat_cs *cs,
                                      uint32_t n_vertices);
int wildcat_cs_commit_triangle_payload(struct wildcat_cs *cs,
                                       uint32_t n_vertices);
uint32_t *wildcat_cs_primitive_payload(struct wildcat_cs *cs,
                                       uint32_t n_vertices);
int wildcat_cs_commit_primitive_payload(struct wildcat_cs *cs,
                                        uint32_t n_vertices);

/*
 * ABI 1.110: one packet of the edge-flagged polygon -- the native n-gon state
 * wildcat_cs_begin opened for WC3C_CMD_PRIM_POLYGON, with an edge flag per
 * vertex (DRM_WILDCAT_CMD_PRIM_POLYGON_EDGE).  `vertices` is the plain
 * untextured float layout in HOST order (r g b [a] x y z, the alpha present
 * when cs->rgba_vertices), `flags` one byte a vertex; 3..511 vertices.  The
 * caller splits a longer polygon (wc3c_polygon_edge_split).
 */
bool wildcat_cs_room_for_polygon_edge(const struct wildcat_cs *cs,
                                      uint32_t n_vertices);
int wildcat_cs_polygon_edge(struct wildcat_cs *cs, const float *vertices,
                            const uint8_t *flags, uint32_t n_vertices);

/*
 * Texture memory.  ABI 1.21 extends the original 2D allocation with native 3D
 * volume geometry; cube maps remain six ordinary 2D allocations.
 *
 * Both extents must be powers of two: the sampler's configuration register
 * carries only log2 of each, so a non-power-of-two texture cannot be described
 * to it at all.  `wildcat_cs_tex_alloc` returns 0 and fills `*out_address` on
 * success; ENOSPC (which the caller must distinguish, so errno is left set)
 * means the pool is full and something has to be freed.
 */
/*
 * `format` (ABI 1.92) is a DRM_WILDCAT_TEX_FORMAT_*: the map's storage at
 * ALLOC, the host layout of the texels at an upload.  Anything but RGBA8
 * needs cs->texel_formats_supported.
 */
int wildcat_cs_tex_alloc(struct wildcat_cs *cs, uint32_t target,
                         uint32_t width, uint32_t height, uint32_t depth,
                         uint32_t level, uint32_t format,
                         uint32_t *out_address);
/*
 * ABI 1.60.  Fill an already-allocated texture from another process's render
 * target with the engine, instead of mapping that process's pixels and
 * uploading them.  `src_gem_handle` is a handle in THIS file's table, imported
 * from the producer, which named its target with it.
 *
 * Returns 0, or -1 with errno set; ENOENT means the object names no target,
 * which is the ordinary "that buffer is just memory" case and wants the upload
 * path instead.
 */
int wildcat_cs_texcopy(struct wildcat_cs *cs, uint32_t src_gem_handle,
                       uint32_t dst_address, uint32_t tex_w, uint32_t tex_h,
                       uint32_t width, uint32_t height);

/*
 * ABI 1.97: copy a rectangle of the caller's own current target into an RGBA8
 * texture allocation.  src_y is the top-origin row of the rectangle's top;
 * texture row dst_y + k takes source row src_y + height - 1 - k.
 */
int wildcat_cs_texcopy_target(struct wildcat_cs *cs, uint32_t dst_address,
                              uint32_t tex_w, uint32_t tex_h, uint32_t src_x,
                              uint32_t src_y, uint32_t dst_x, uint32_t dst_y,
                              uint32_t width, uint32_t height);

/* The whole 2D map at `address`, in `format` (the engine converts). */
int wildcat_cs_tex_readback(struct wildcat_cs *cs, uint32_t address,
                            uint32_t width, uint32_t height, uint32_t format,
                            void *texels);
int wildcat_cs_generate_mipmap(struct wildcat_cs *cs, uint32_t width,
                               uint32_t height, uint32_t levels,
                               const uint32_t *address);

int wildcat_cs_tex_upload(struct wildcat_cs *cs, uint32_t target,
                          uint32_t address, uint32_t width, uint32_t height,
                          uint32_t depth, uint32_t format,
                          const void *texels);
/* ABI 1.67: load rows [y, y + rows) of a 2D map from `texels`, which holds
 * width * rows texels.  Only when cs->tex_rows_supported. */
int wildcat_cs_tex_upload_rows(struct wildcat_cs *cs, uint32_t address,
                               uint32_t width, uint32_t height, uint32_t y,
                               uint32_t rows, uint32_t format,
                               const void *texels);
/* ABI 1.70: load columns [x, x + cols) of rows [y, y + rows) of a 2D map from
 * `texels`, whose rows are `stride` bytes apart (0 = packed).  Only when
 * cs->tex_rect_supported. */
int wildcat_cs_tex_upload_rect(struct wildcat_cs *cs, uint32_t address,
                               uint32_t width, uint32_t height, uint32_t x,
                               uint32_t y, uint32_t cols, uint32_t rows,
                               uint32_t stride, uint32_t format,
                               const void *texels);
/* Host bytes per texel of a DRM_WILDCAT_TEX_FORMAT_*, 0 for an unknown one
 * (the kernel's __CGTexelFormatTable dwBytesPerTexel). */
uint32_t wildcat_cs_tex_format_bytes(uint32_t format);
/* The `size` a struct drm_wildcat_texture request declares to this kernel. */
uint32_t wildcat_cs_tex_req_size(const struct wildcat_cs *cs);

/*
 * ABI 1.66 snapshots, producer side.  `wildcat_cs_snapshot_get` returns the
 * slot of window-system resource `res` (named by `gem_handle` in this file),
 * creating it -- a `width`x`height` frame's power-of-two texture, attached to
 * the buffer -- only when `create` is set.  false when there is none and none
 * could be made; the caller then presents the way it did before snapshots.
 *
 * `wildcat_cs_snapshot_copy` has the engine copy the bound target into it and
 * reports in `*grants` how many other files sample it; `_invalidate` tells the
 * kernel it does not hold the buffer's frame.  Both 0 or -1 with errno.
 */
bool wildcat_cs_snapshot_get(struct wildcat_cs *cs, const void *res,
                             uint32_t gem_handle, uint32_t width,
                             uint32_t height, bool create,
                             struct wildcat_snapshot_slot *out);
int wildcat_cs_snapshot_copy(struct wildcat_cs *cs, uint32_t gem_handle,
                             uint32_t width, uint32_t height, uint32_t *grants,
                             uint32_t *serial, const uint32_t damage[4]);
void wildcat_cs_x11_update(struct wildcat_cs *cs);
void wildcat_cs_x11_check_mode(struct wildcat_cs *cs);
int wildcat_cs_snapshot_invalidate(struct wildcat_cs *cs, uint32_t gem_handle);
/* Consumer side: the snapshot of an imported buffer, granted to this file.
 * -1 with ENOENT (no snapshot) or ENODATA (no frame in it yet) is the ordinary
 * "sample it some other way" answer. */
int wildcat_cs_snapshot_bind(struct wildcat_cs *cs, uint32_t gem_handle,
                             uint32_t *address, uint32_t *width,
                             uint32_t *height);
void wildcat_snapshots_init(struct wildcat_snapshots *snapshots);
void wildcat_snapshots_fini(struct wildcat_snapshots *snapshots);
/* A resource is going away: free its snapshot texture, if it has one. */
void wildcat_snapshots_release(struct wildcat_snapshots *snapshots,
                               int drm_fd, const void *res);
void wildcat_cs_tex_free(struct wildcat_cs *cs, uint32_t target,
                         uint32_t address, uint32_t width, uint32_t height,
                         uint32_t depth, uint32_t format);

/* Largest texture this path can carry, in texels each way, given the kernel's
 * upload bounce.  Refusing up front is what lets the caller warn and draw
 * untextured instead of discovering it one failed ioctl later. */
bool wildcat_cs_tex_uploadable(const struct wildcat_cs *cs, uint32_t target,
                               uint32_t width, uint32_t height,
                               uint32_t depth);

/* Point texture unit `unit` (0 or 1) at an allocation `wildcat_cs_tex_alloc`
 * returned and apply the GL sampler state for the next draws.  Unit 1 is only
 * ever consumed alongside an enabled unit 0; see struct wildcat_cs. */
void wildcat_cs_bind_texture(struct wildcat_cs *cs, uint32_t unit,
                             uint32_t target,
                             const uint32_t addresses[6], uint32_t width,
                             uint32_t height, uint32_t depth,
                             uint32_t min_filter, uint32_t mag_filter,
                             uint32_t wrap_s, uint32_t wrap_t,
                             uint32_t wrap_r, uint32_t border_color,
                             uint32_t env_mode, uint32_t base_format,
                             uint32_t env_color);

/* ABI 1.93: the GL_COMBINE state a unit uses when it is bound with env_mode
 * WC3C_TEXENV_COMBINE.  Kept across binds; read only under that mode. */
void wildcat_cs_set_texenv_combine(struct wildcat_cs *cs, uint32_t unit,
                                   const struct wc3c_tex_combine *combine);

/* ABI 1.92: the storage of the map(s) a unit was just bound to, a
 * DRM_WILDCAT_TEX_FORMAT_*.  Must follow the bind, which resets it to RGBA8. */
void wildcat_cs_bind_texture_format(struct wildcat_cs *cs, uint32_t unit,
                                    uint32_t format);

/* Optional mip chain for a unit already bound above; see the definition.  Must
 * follow the bind, which resets the chain to a single level. */
void wildcat_cs_bind_texture_levels(struct wildcat_cs *cs, uint32_t unit,
                                    uint32_t levels,
                                    const uint32_t *level_address,
                                    float min_lod, float max_lod);
void wildcat_cs_bind_texture_lod_bias(struct wildcat_cs *cs, uint32_t unit,
                                      float bias);

/* Turn one unit off for subsequent draws (keeps every allocation).  Turning
 * unit 0 off turns unit 1 off with it: unit 1 alone is not a state this driver
 * builds, and the emitter refuses it. */
void wildcat_cs_disable_texture_unit(struct wildcat_cs *cs, uint32_t unit);

/* Turn texturing off entirely for subsequent draws. */
void wildcat_cs_disable_texture(struct wildcat_cs *cs);

/* How many texture units the next draw will sample: 0, 1 or 2. */
uint32_t wildcat_cs_units(const struct wildcat_cs *cs);

/* Texture coordinate floats per vertex the next draw's layout carries: 0 when
 * untextured, 2 for one 2D unit, 3 for one 3D/cube unit, 4 for two units. */
uint32_t wildcat_cs_texcoords(const struct wildcat_cs *cs);

/* Store the GL polygon-offset state; emitted by the next begin. */
void wildcat_cs_set_polygon_offset(struct wildcat_cs *cs, bool fill_enabled,
                                   float factor, float units);

/*
 * Store the GL polygon stipple; emitted by the next begin.  `mask` is Gallium's
 * pipe_poly_stipple: 32 rows with bit 31 the leftmost pixel, row 0 the TOP row.
 * Both the row order and the bit order are reversed on the way in -- see the
 * emitter, where each half is a measurement.  NULL disables.
 */
void wildcat_cs_set_polygon_stipple(struct wildcat_cs *cs, bool enabled,
                                    const uint32_t mask[32]);
void wildcat_cs_set_polygon_smooth(struct wildcat_cs *cs, bool enabled);

/*
 * Combined transform for the next begin.  `m` is 16 floats in stream order --
 * row-major for a column vector, the transpose of GL's glLoadMatrixf order; see
 * wc3c_emit_transform.  NULL restores the identity, which is what a client
 * submitting clip-space positions wants.
 */
void wildcat_cs_set_transform(struct wildcat_cs *cs, const float *m);

/*
 * The modelview alone, for eye-space fog (ABI 1.32).  Same stream order as
 * wildcat_cs_set_transform.  NULL means "this frame has no fog", and it must be
 * NULL whenever fog is off: the kernel rejects a stream that carries one
 * without the other.
 */
void wildcat_cs_set_modelview(struct wildcat_cs *cs, const float *m);
/* ABI 1.42: `enable_mask` bit i = plane i, up to six; NULL planes disables. */
void wildcat_cs_set_clip(struct wildcat_cs *cs, uint32_t enable_mask,
                         const float planes[6][4]);

/*
 * Backface culling for the next begin.  `front_ccw` is the winding in the
 * hardware's bottom-origin device space, which is where glFrontFace is defined
 * -- not Gallium's y-down framebuffer space.
 */
void wildcat_cs_set_cull(struct wildcat_cs *cs, bool enabled, bool cull_front,
                         bool front_ccw);
/*
 * ABI 1.43: the polygon mode of each face (WC3C_POLYGON_*), front and back in
 * the same device-space facing convention as wildcat_cs_set_cull -- and reset
 * to FILL by every wildcat_cs_set_cull, so call this AFTER it.  Triangle
 * streams only; wildcat_cs_begin refuses the rest.
 */
void wildcat_cs_set_polygon_mode(struct wildcat_cs *cs, uint32_t front,
                                 uint32_t back);
/*
 * ABI 1.44: the lighting state for the next begin (a copy; NULL disables).
 * `enabled` draws run the lit routines and their vertices carry a normal after
 * the colour.  Refused by wildcat_cs_begin beside two units, a 3D/cube
 * target, fog, multisampling, user clipping or points/lines.
 */
void wildcat_cs_set_lighting(struct wildcat_cs *cs,
                             const struct wc3c_lighting_state *light);
/*
 * ABI 1.50: texgen for the next begin.  `codes` is the packed
 * register-110..113 word set (0 disables); `normal_matrix` is the modelview
 * inverse-transpose 3x3, ROW-MAJOR, any rescale folded in; `modelview` is the
 * real modelview in wildcat_cs_set_transform's stream order.  Refused by
 * wildcat_cs_begin beside lighting, fog, two units, a 3D target,
 * multisampling, user clipping, a non-FILL polygon mode or points/lines.
 */
void wildcat_cs_set_texgen(struct wildcat_cs *cs, uint32_t codes,
                           const float *normal_matrix, const float *modelview);
/*
 * ABI 1.80: GL_OBJECT_LINEAR codes with their `planes` (rows S, T, R, Q; NULL
 * when no code is WC3C_TEXGEN_OBJECT) and/or a live texture `matrix`
 * (row-major, NULL for the identity) for the next begin.  Neither reads the
 * normal or the modelview, so the identity goes out for both.  Held to the
 * texgen contract above, one 2D unit.
 */
/* ABI 1.91: which hardware unit the texgen set above generates for. */
void wildcat_cs_set_texgen_unit(struct wildcat_cs *cs, unsigned unit);
void wildcat_cs_set_texgen_linear(struct wildcat_cs *cs, uint32_t codes,
                                  const float planes[4][4],
                                  const float *matrix);
/* ABI 1.51: the native n-gon class for the next begin (a WC3C_CMD_PRIM_*
 * value, 0 disables).  The committed triangle payload is then emitted as one
 * primitive of that class instead of a triangle list. */
void wildcat_cs_set_ngon(struct wildcat_cs *cs, uint32_t prim);
void wildcat_cs_set_projective(struct wildcat_cs *cs, bool projective);
/* The filled native class for the next committed payload (0 = triangles). */
void wildcat_cs_set_prim_class(struct wildcat_cs *cs, uint32_t prim);

/* ABI 1.108: whether a native class is a triangle strip or fan. */
static inline bool
wildcat_cs_strip_fan_class(uint32_t prim)
{
   return prim == WC3C_CMD_PRIM_TRIANGLE_STRIP ||
          prim == WC3C_CMD_PRIM_TRIANGLE_FAN;
}

/* ABI 1.109: whether a native class is a line strip or loop. */
static inline bool
wildcat_cs_line_strip_class(uint32_t prim)
{
   return prim == WC3C_CMD_PRIM_LINE_STRIP ||
          prim == WC3C_CMD_PRIM_LINE_LOOP;
}

/*
 * Copy a rectangle of the render target into `dst`, `stride` bytes per row,
 * rows top-first.  Flag zero returns canonical XRGB8888; DEPTH returns native
 * raw depth words.  Returns 0 on success.  The caller must have drained its
 * own rendering first (wildcat_cs_finish).
 */
int wildcat_cs_readback(struct wildcat_cs *cs, uint32_t flags,
                        uint32_t x, uint32_t y,
                        uint32_t width, uint32_t height, void *dst,
                        uint32_t stride);
/*
 * ABI 1.69: write `height` rows of `width` raw depth words from `src`, `stride`
 * bytes apart, top row first, into the target's depth plane at top-origin
 * (x, y) -- wildcat_cs_readback(DEPTH)'s inverse, in its encoding.  Flushes
 * the batch first, so it is ordered behind every draw issued before it, and
 * the write is complete when it returns 0.
 */
int wildcat_cs_zs_write(struct wildcat_cs *cs, uint32_t x, uint32_t y,
                        uint32_t width, uint32_t height, const void *src,
                        uint32_t stride);
int wildcat_cs_stencil_write(struct wildcat_cs *cs, uint32_t x, uint32_t y,
                             uint32_t width, uint32_t height, const void *src,
                             uint32_t stride);

/*
 * ABI 1.45: copy a rectangle of the render target onto itself through the
 * vendor's native engine copy.  Coordinates are top-origin device rows, the
 * readback ioctl's convention; the kernel orders the copy behind every queued
 * draw and picks an overlap-safe walk.  Returns 0 on success.
 */
/* The engine copy's signed 12.19 unit zoom (ABI 1.49). */
#define WC_COPY_ZOOM_ONE 0x00080000u
int wildcat_cs_copy_rect(struct wildcat_cs *cs,
                         uint32_t src_x, uint32_t src_y,
                         uint32_t dst_x, uint32_t dst_y,
                         uint32_t width, uint32_t height,
                         uint32_t zoom_x, uint32_t zoom_y);

/* True when the next draw will use an ST/STR vertex layout. */
bool wildcat_cs_textured(const struct wildcat_cs *cs);

/* Append one triangle-list packet of `n_vertices` (a positive multiple of
 * three, at most WC3C_MAX_PRIM_TRI_VERTICES).  The active fragment and texture
 * state select packed r,g,b,x,y,z / r,g,b,a,x,y,z / s,t,r,g,b,x,y,z vertices.
 * Returns 0 on success, -1 if it does not fit. */
int wildcat_cs_triangles(struct wildcat_cs *cs, const float *vertices,
                         uint32_t n_vertices);

/* True when another `n_vertices` triangle packet still fits in this stream. */
bool wildcat_cs_room_for(const struct wildcat_cs *cs, uint32_t n_vertices);

#define WILDCAT_CS_PACKED_COLOR	1u	/* the colour as one RGBA8 word */
#define WILDCAT_CS_PACKED_XYZW	4u	/* the position as x,y,z,w */
#define WILDCAT_CS_PACKED_XY	2u	/* the position as x, y */
/* The stream's state allows a packed triangle list (ABI 1.72). */
bool wildcat_cs_packed_ok(const struct wildcat_cs *cs);

/* Append the flush trailer, upload and submit as DRM_WILDCAT_SUBMIT_DRAW,
 * then wait for the source-consumed fence.  Returns 0 on success. */
int wildcat_cs_submit(struct wildcat_cs *cs);

/* True when committed primitives are waiting in the stream for a submission. */
bool wildcat_cs_batch_pending(const struct wildcat_cs *cs);

/*
 * Submit whatever the batch holds, if anything.  Returns 0 when there was
 * nothing to do as well as on a successful submission, so a caller that merely
 * needs prior draws to have reached the kernel can call it unconditionally.
 * Every operation below already does; it is public for the layers above that
 * take a shortcut around them (the softpipe divert, a framebuffer rebind).
 */
int wildcat_cs_flush(struct wildcat_cs *cs);

/* DRM_WILDCAT_SUBMIT_FINISH plus DRM_WILDCAT_WAIT_RENDER: drain the fragment
 * pipeline for everything submitted so far.  Returns 0 on success. */
int wildcat_cs_finish(struct wildcat_cs *cs);

/* DRM_WILDCAT_SUBMIT_SWAP plus DRM_WILDCAT_WAIT_RENDER: present the completed
 * draw image and select the next hidden draw image.  Returns 0 on success. */
int wildcat_cs_swap(struct wildcat_cs *cs);

/* Per-client double buffering; best effort, see wildcat_cs.c. */
int wildcat_cs_set_double_buffer(struct wildcat_cs *cs, bool enable);

/* ABI 1.55: draw a windowed drawable's band into the hidden image (never
 * presented; X paints the window from the freshened buffer).  Best effort:
 * without the feature the band stays on the displayed image as before. */
int wildcat_cs_set_hidden_draw(struct wildcat_cs *cs, bool enable);
static inline bool
wildcat_cs_has_hidden_draw(const struct wildcat_cs *cs)
{
   return cs->hidden_draw && !cs->x11_suspended;
}

/*
 * The windowed client shares the hidden image's band with another file, so
 * its colour, depth and stencil must live in an independent kernel target.
 * The first holder keeps the band; it is the only one that can.
 */
static inline bool
wildcat_cs_x11_independent(const struct wildcat_cs *cs)
{
   return cs->x11_independent_supported && cs->hidden_draw &&
          !cs->x11_suspended &&
          (cs->hidden_lease->contended || cs->x11_independent_always);
}

/* Acquire/release the native store and resolver for this DRM file. */
int wildcat_cs_set_msaa(struct wildcat_cs *cs, unsigned samples);

/* Set the exact RHEL3 live GL multisample-control word for the next draw. */
int wildcat_cs_set_msaa_control(struct wildcat_cs *cs, uint32_t msctrl);

/* Select the live display or a bounded kernel-owned offscreen target.  Target
 * switches are render-finished boundaries and OFFSCREEN disables the display
 * double buffer first. */
int wildcat_cs_render_target_attach_gem(struct wildcat_cs *cs,
                                        uint32_t gem_handle);
int wildcat_cs_set_draw_front(struct wildcat_cs *cs, bool front);
int wildcat_cs_set_target(struct wildcat_cs *cs, bool offscreen,
                          uint32_t width, uint32_t height);

/* Typed full-target clear.  `buffers` uses DRM_WILDCAT_CLEAR_* bits; `argb`
 * and `color_mask` are canonical AARRGGBB for ABI 1.20, and `depth` is
 * UNORM32.  `stencil` and `stencil_mask` are 8-bit and used only with
 * DRM_WILDCAT_CLEAR_STENCIL (ABI 1.34).  Color-only falls back to legacy
 * SUBMIT_CLEAR on a pre-1.5 kernel.  Returns 0 on success. */
int wildcat_cs_clear(struct wildcat_cs *cs, uint32_t buffers,
                     uint32_t argb, uint32_t depth, uint32_t color_mask,
                     bool alpha_buffer, uint32_t stencil,
                     uint32_t stencil_mask);

/* Synchronous typed accumulation operation.  clear_rgba is signed-15 and is
 * used only by CLEAR; color_mask is canonical AARRGGBB and used only by
 * RETURN.  The scalar is translated to the exact RHEL3 factor here. */
int wildcat_cs_accum(struct wildcat_cs *cs, uint32_t op, float value,
                     const int32_t clear_rgba[4], uint32_t color_mask,
                     bool alpha_buffer, uint32_t x, uint32_t y,
                     uint32_t width, uint32_t height);
void wildcat_cs_accum_release(struct wildcat_cs *cs);

#endif
