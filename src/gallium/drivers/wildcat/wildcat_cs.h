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
   bool dest_alpha_supported;
   bool texture_supported;
   bool texture_targets_supported;
   bool rgba_vertices;
   bool points_lines_supported;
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
   /* Polygon offset; prev_armed tracks the persistent Cougar register 7. */
   struct wc3c_polygon_offset_state poly_offset;
   bool polygon_offset_supported;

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
   struct wc3c_cull_state cull;
   bool readback_supported;
   bool depth_readback_supported;
   bool scissor_supported;
   /* Largest TEX_UPLOAD texel payload the kernel will take, from
    * drm_wildcat_get_info.  Not a constant: it is the size of the kernel's
    * DMA bounce buffer and it has already changed once. */
   uint32_t max_texture_bytes;
   /* Per-client double buffering (ABI 1.14). */
   bool double_buffer_supported;
   bool double_buffered;
   bool warned_double_buffer;
   /* Bytes of texture memory the kernel will hand out (ABI 1.15); 0 means the
    * kernel is older and only one texture can be live, at address 0. */
   uint64_t tex_pool_bytes;
   bool multi_texture_supported;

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

   /* SWAP split into its two ioctls; see wildcat_cs_swap. */
   int64_t swap_ioctl_t0;
   int64_t swap_submit_ns;
   int64_t swap_wait_ns;
   unsigned swap_count;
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
 * Texture memory.  ABI 1.21 extends the original 2D allocation with native 3D
 * volume geometry; cube maps remain six ordinary 2D allocations.
 *
 * Both extents must be powers of two: the sampler's configuration register
 * carries only log2 of each, so a non-power-of-two texture cannot be described
 * to it at all.  `wildcat_cs_tex_alloc` returns 0 and fills `*out_address` on
 * success; ENOSPC (which the caller must distinguish, so errno is left set)
 * means the pool is full and something has to be freed.
 */
int wildcat_cs_tex_alloc(struct wildcat_cs *cs, uint32_t target,
                         uint32_t width, uint32_t height, uint32_t depth,
                         uint32_t *out_address);
int wildcat_cs_tex_upload(struct wildcat_cs *cs, uint32_t target,
                          uint32_t address, uint32_t width, uint32_t height,
                          uint32_t depth, const void *rgba8);
void wildcat_cs_tex_free(struct wildcat_cs *cs, uint32_t target,
                         uint32_t address, uint32_t width, uint32_t height,
                         uint32_t depth);

/* Largest texture this path can carry, in texels each way, given the kernel's
 * upload bounce.  Refusing up front is what lets the caller warn and draw
 * untextured instead of discovering it one failed ioctl later. */
bool wildcat_cs_tex_uploadable(const struct wildcat_cs *cs, uint32_t target,
                               uint32_t width, uint32_t height,
                               uint32_t depth);

/* Point texture unit 0 at an allocation `wildcat_cs_tex_alloc` returned and
 * apply the GL sampler state for the next draws. */
void wildcat_cs_bind_texture(struct wildcat_cs *cs, uint32_t target,
                             const uint32_t addresses[6], uint32_t width,
                             uint32_t height, uint32_t depth,
                             uint32_t min_filter, uint32_t mag_filter,
                             uint32_t wrap_s, uint32_t wrap_t,
                             uint32_t wrap_r, uint32_t border_color,
                             uint32_t env_mode, uint32_t base_format);

/* Turn texturing off for subsequent draws (keeps every allocation). */
void wildcat_cs_disable_texture(struct wildcat_cs *cs);

/* Store the GL polygon-offset state; emitted by the next begin. */
void wildcat_cs_set_polygon_offset(struct wildcat_cs *cs, bool fill_enabled,
                                   float factor, float units);

/*
 * Combined transform for the next begin.  `m` is 16 floats in stream order --
 * row-major for a column vector, the transpose of GL's glLoadMatrixf order; see
 * wc3c_emit_transform.  NULL restores the identity, which is what a client
 * submitting clip-space positions wants.
 */
void wildcat_cs_set_transform(struct wildcat_cs *cs, const float *m);

/*
 * Backface culling for the next begin.  `front_ccw` is the winding in the
 * hardware's bottom-origin device space, which is where glFrontFace is defined
 * -- not Gallium's y-down framebuffer space.
 */
void wildcat_cs_set_cull(struct wildcat_cs *cs, bool enabled, bool cull_front,
                         bool front_ccw);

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

/* Typed full-target clear.  `buffers` uses DRM_WILDCAT_CLEAR_* bits; `argb`
 * and `color_mask` are canonical AARRGGBB for ABI 1.20, and `depth` is
 * UNORM32.  Color-only falls back to legacy SUBMIT_CLEAR on a pre-1.5 kernel.
 * Returns 0 on success. */
int wildcat_cs_clear(struct wildcat_cs *cs, uint32_t buffers,
                     uint32_t argb, uint32_t depth, uint32_t color_mask,
                     bool alpha_buffer);

#ifdef __cplusplus
}
#endif

#endif
