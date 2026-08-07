/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#ifndef WILDCAT_CS_H
#define WILDCAT_CS_H

#include <stdbool.h>
#include <stdint.h>

#include "drm-uapi/wildcat_drm.h"

#include "wildcat_3d_client.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Client command stream: the wildcat_3d_client.h emitter plus the GEM buffer
 * object and the DRM_IOCTL_WILDCAT_SUBMIT plumbing the kernel validator wants.
 *
 * The kernel caps one DRAW at WC_SUBMIT_MAX_WORDS (a ring slot minus its own
 * privileged prefix, currently ~63k words) and at
 * DRM_WILDCAT_SUBMIT_MAX_ENTRIES typed entries.  WILDCAT_CS_MAX_WORDS stays
 * well inside both so the command BO can be a single fixed allocation.
 */
#define WILDCAT_CS_MAX_WORDS 32768u

struct wildcat_cs {
   int drm_fd;
   bool depth_supported;
   bool blend_supported;
   bool texture_supported;
   bool rgba_vertices;

   /*
    * Texture unit 0.  `texture.enabled` drives the whole textured path: the
    * ST vertex layout, the sampler bind block and the shared geometry/vertex
    * mode bits.  `tex_live` tracks the kernel-side DRM_WILDCAT_TEX_ALLOC so a
    * re-upload can free it first -- the kernel keeps exactly one at a time.
    */
   struct wc3c_texture_state texture;
   /* Polygon offset; prev_armed tracks the persistent Cougar register 7. */
   struct wc3c_polygon_offset_state poly_offset;
   bool polygon_offset_supported;
   bool readback_supported;
   bool scissor_supported;
   /* Largest TEX_UPLOAD texel payload the kernel will take, from
    * drm_wildcat_get_info.  Not a constant: it is the size of the kernel's
    * DMA bounce buffer and it has already changed once. */
   uint32_t max_texture_bytes;
   /* Per-client double buffering (ABI 1.14). */
   bool double_buffer_supported;
   bool double_buffered;
   bool warned_double_buffer;
   bool tex_live;
   /* Geometry of the LIVE kernel allocation, kept independently of
    * `texture` (which wildcat_cs_disable_texture clears): TEX_FREE must
    * echo the live allocation's real extents and address or the kernel's
    * validation rejects it and the single slot is stuck -EBUSY. */
   uint32_t tex_width, tex_height;
   uint32_t tex_address;

   uint32_t words[WILDCAT_CS_MAX_WORDS];
   struct wc3c_entry entries[WC3C_MAX_ENTRIES];
   struct wc3c_stream stream;

   /* Command BO, created lazily and reused for every submission. */
   uint32_t bo_handle;
   uint32_t bo_words;
   void *bo_map;
   uint64_t bo_map_size;

   /* Latest sequences returned by the kernel, for diagnostics. */
   uint64_t last_draw_seq;
   uint64_t last_render_seq;

   /* Work has been submitted whose fragments have not been drained yet. */
   bool render_pending;
};

/*
 * Size of the surface the first active CRTC is scanning out.  That surface is
 * what the kernel binds as the 3D render target, so the client does not choose
 * it — it has to ask.  Returns false when no CRTC has a valid mode, which is
 * the normal state before anything has done a modeset.
 */
bool wildcat_cs_query_scanout(int drm_fd, unsigned *width, unsigned *height);

void wildcat_cs_init(struct wildcat_cs *cs, int drm_fd,
                     const struct drm_wildcat_get_info *info);
void wildcat_cs_fini(struct wildcat_cs *cs);

/* Reset the stream and emit the shared state block for a `width`x`height`
 * target, followed by the effective combined fragment state on ABI 1.6.
 * Pre-1.6 kernels retain the depth-only ABI 1.5 path and reject effective
 * blend/alpha state.  Returns 0 on success. */
int wildcat_cs_begin(struct wildcat_cs *cs, uint32_t width, uint32_t height,
                     const struct wc3c_fragment_state *fragment);

/*
 * Upload one 2D RGBA8 level to texture unit 0 and make it the active texture.
 * `rgba8` is width*height tightly packed R,G,B,A bytes.  Both extents must be
 * powers of two: the sampler's configuration register carries only log2 of
 * each, so a non-power-of-two texture cannot be described to it at all.
 * Returns 0 on success.
 */
int wildcat_cs_set_texture(struct wildcat_cs *cs, uint32_t width,
                           uint32_t height, const void *rgba8,
                           uint32_t min_filter, uint32_t mag_filter,
                           uint32_t wrap_s, uint32_t wrap_t);

/* Turn texturing off for subsequent draws (keeps the allocation). */
void wildcat_cs_disable_texture(struct wildcat_cs *cs);

/* Store the GL polygon-offset state; emitted by the next begin. */
void wildcat_cs_set_polygon_offset(struct wildcat_cs *cs, bool fill_enabled,
                                   float factor, float units);

/*
 * Copy a rectangle of the render target into `dst` as canonical XRGB8888,
 * `stride` bytes per row, rows top-first.  Returns 0 on success.  The caller
 * must have drained its own rendering first (wildcat_cs_finish).
 */
int wildcat_cs_readback(struct wildcat_cs *cs, uint32_t x, uint32_t y,
                        uint32_t width, uint32_t height, void *dst,
                        uint32_t stride);

/* Release the kernel's single texture slot, if this stream owns one. */
void wildcat_cs_free_texture(struct wildcat_cs *cs);

/* True when the next draw will use the ST vertex layout. */
bool wildcat_cs_textured(const struct wildcat_cs *cs);

/* Append one triangle-list packet of `n_vertices` (a positive multiple of
 * three, at most WC3C_MAX_PRIM_TRI_VERTICES).  The active fragment and texture
 * state select packed r,g,b,x,y,z / r,g,b,a,x,y,z / s,t,r,g,b,x,y,z vertices.
 * Returns 0 on success, -1 if it does not fit. */
int wildcat_cs_triangles(struct wildcat_cs *cs, const float *vertices,
                         uint32_t n_vertices);

/* True when another `n_vertices` triangle packet still fits in this stream. */
bool wildcat_cs_room_for(const struct wildcat_cs *cs, uint32_t n_vertices);

/* Append the flush trailer, upload and submit as DRM_WILDCAT_SUBMIT_DRAW,
 * then wait for the source-consumed fence.  Returns 0 on success. */
int wildcat_cs_submit(struct wildcat_cs *cs);

/* DRM_WILDCAT_SUBMIT_FINISH plus DRM_WILDCAT_WAIT_RENDER: drain the fragment
 * pipeline for everything submitted so far.  Returns 0 on success. */
int wildcat_cs_finish(struct wildcat_cs *cs);

/* DRM_WILDCAT_SUBMIT_SWAP plus DRM_WILDCAT_WAIT_RENDER: present the completed
 * draw image and select the next hidden draw image.  Returns 0 on success. */
int wildcat_cs_swap(struct wildcat_cs *cs);

/* Per-client double buffering; best effort, see wildcat_cs.c. */
int wildcat_cs_set_double_buffer(struct wildcat_cs *cs, bool enable);

/* Typed full-target clear.  `buffers` uses DRM_WILDCAT_CLEAR_* bits, `xrgb`
 * is canonical XRGB8888, and `depth` is UNORM32.  Color-only falls back to
 * legacy SUBMIT_CLEAR on a pre-1.5 kernel.  Returns 0 on success. */
int wildcat_cs_clear(struct wildcat_cs *cs, uint32_t buffers,
                     uint32_t xrgb, uint32_t depth);

#ifdef __cplusplus
}
#endif

#endif
