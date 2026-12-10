/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include "util/u_memory.h"
#include "frontend/sw_winsys.h"
#include "softpipe/sp_public.h"

#include <xf86drm.h>

#include "wildcat_context.h"
#include "wildcat_cs.h"
#include "wildcat_fence.h"
#include "wildcat_public.h"
#include "wildcat_resource.h"
#include "wildcat_screen.h"
#include "wildcat_vbuf.h"

static const char *
wildcat_get_name(struct pipe_screen *screen)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);

   if (wildcat->have_drm_info &&
       (wildcat->drm_info.features & DRM_WILDCAT_FEATURE_SUBMIT) &&
       wildcat_native_mode() != WILDCAT_NATIVE_OFF)
      return "Wildcat 4 / XVR-1200 (native draw submission)";
   if (wildcat->have_drm_info &&
       (wildcat->drm_info.features & DRM_WILDCAT_FEATURE_GEOMETRY_UCODE))
      return "Wildcat 4 / XVR-1200 (geometry firmware; softpipe bootstrap)";
   if (wildcat->have_drm_info)
      return "Wildcat 4 / XVR-1200 (DRM ABI; softpipe bootstrap)";
   return "Wildcat 4 / XVR-1200 (softpipe bootstrap)";
}

static const char *
wildcat_get_vendor(struct pipe_screen *screen)
{
   (void)screen;
   return "Mesa";
}

static const char *
wildcat_get_device_vendor(struct pipe_screen *screen)
{
   (void)screen;
   return "3Dlabs";
}

static bool
wildcat_is_format_supported(struct pipe_screen *screen,
                            enum pipe_format format,
                            enum pipe_texture_target target,
                            unsigned sample_count,
                            unsigned storage_sample_count,
                            unsigned bindings)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);

   /* Native 4x storage is a window/resolver lifetime, not a general Gallium
    * resource.  Declining it here keeps multisample FBOs honest. */
   if (sample_count > 1 || storage_sample_count > 1)
      return false;
   return wildcat->fallback_is_format_supported(
      screen, format, target, sample_count, storage_sample_count, bindings);
}

static bool
wildcat_is_native_window_msaa_supported(struct pipe_screen *screen,
                                        enum pipe_format color_format,
                                        enum pipe_format zs_format,
                                        unsigned sample_count,
                                        bool double_buffered)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);

   if (wildcat->render_node || !wildcat->have_drm_info ||
       wildcat->drm_info.abi_major != DRM_WILDCAT_ABI_MAJOR ||
       wildcat->drm_info.abi_minor < 39 ||
       !(wildcat->drm_info.features & DRM_WILDCAT_FEATURE_MSAA4) ||
       (sample_count != 4 &&
        !(sample_count == 8 && wildcat->drm_info.abi_minor >= 104 &&
          (wildcat->drm_info.features2 & DRM_WILDCAT_FEATURE2_MSAA8)) &&
        !(sample_count == 16 && wildcat->drm_info.abi_minor >= 105 &&
          (wildcat->drm_info.features2 & DRM_WILDCAT_FEATURE2_MSAA16))) ||
       !double_buffered)
      return false;

   switch (color_format) {
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_A8R8G8B8_UNORM:
      if (sample_count != 4 || wildcat->drm_info.abi_minor < 106 ||
          !(wildcat->drm_info.features2 & DRM_WILDCAT_FEATURE2_MSAA_ALPHA))
         return false;
      break;
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   /* GLX's BGRX8888 config aliases to host-order X8R8G8B8 on SPARC64.
    * This is the XRGB8888 window format exported by the Wildcat DDX. */
   case PIPE_FORMAT_X8R8G8B8_UNORM:
      break;
   default:
      return false;
   }

   switch (zs_format) {
   case PIPE_FORMAT_NONE:
   case PIPE_FORMAT_Z16_UNORM:
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_X8Z24_UNORM:
   case PIPE_FORMAT_Z32_UNORM:
      return true;
   default:
      return false;
   }
}

static void
wildcat_screen_destroy(struct pipe_screen *screen)
{
   struct wildcat_screen *wildcat = wildcat_screen_from_pipe(screen);
   struct sw_winsys *winsys = wildcat->winsys;
   void (*fallback_destroy)(struct pipe_screen *) =
      wildcat->fallback_destroy;

   screen->winsys_priv = NULL;
   simple_mtx_destroy(&wildcat->hidden_lease.mutex);
   wildcat_snapshots_fini(&wildcat->snapshots);
   FREE(wildcat);

   fallback_destroy(screen);
   winsys->destroy(winsys);
}

struct pipe_screen *
wildcat_screen_create(struct sw_winsys *winsys,
                      const struct pipe_screen_config *config,
                      int drm_fd,
                      const struct drm_wildcat_get_info *drm_info)
{
   struct pipe_screen *screen = softpipe_create_screen(winsys);
   struct wildcat_screen *wildcat;

   (void)config;

   if (!screen)
      return NULL;

   wildcat = CALLOC_STRUCT(wildcat_screen);
   if (!wildcat) {
      screen->destroy(screen);
      return NULL;
   }

   wildcat->winsys = winsys;
   wildcat->drm_fd = drm_fd;
   wildcat->render_node = drmGetNodeTypeFromFd(drm_fd) == DRM_NODE_RENDER;
   simple_mtx_init(&wildcat->hidden_lease.mutex, mtx_plain);
   wildcat_snapshots_init(&wildcat->snapshots);
   wildcat->have_drm_info = drm_info != NULL;
   if (drm_info)
      wildcat->drm_info = *drm_info;
   wildcat->fallback_destroy = screen->destroy;
   wildcat->fallback_context_create = screen->context_create;
   wildcat->fallback_is_format_supported = screen->is_format_supported;
   screen->winsys_priv = wildcat;

   /* Best effort: nothing may have set a mode yet, in which case the draw
    * path re-asks (see wildcat_screen_scanout). */
   if (!wildcat->render_node)
      wildcat_cs_query_scanout(drm_fd, &wildcat->scanout_width,
                               &wildcat->scanout_height);

   screen->destroy = wildcat_screen_destroy;
   screen->get_name = wildcat_get_name;
   screen->get_vendor = wildcat_get_vendor;
   screen->get_device_vendor = wildcat_get_device_vendor;
   screen->context_create = wildcat_context_create;
   screen->is_format_supported = wildcat_is_format_supported;
   screen->is_native_window_msaa_supported =
      wildcat_is_native_window_msaa_supported;

   /* XVR-1200 is PCI 3d3d:07a2.  GLX_MESA_query_renderer's "accelerated"
    * follows the draw path: native submission is the hardware; the softpipe
    * bootstrap (WILDCAT_NATIVE=0) is not. */
   struct pipe_caps *caps = (struct pipe_caps *)&screen->caps;
   caps->vendor_id = 0x3d3d;
   caps->device_id = drm_info ? drm_info->pci_device_id : 0x07a2;
   caps->accelerated = wildcat_native_mode() != WILDCAT_NATIVE_OFF;
   caps->polygon_stipple = caps->accelerated && drm_info &&
      (drm_info->features & DRM_WILDCAT_FEATURE_POLY_STIPPLE) &&
      wildcat_pstipple_enabled();

   /* The native texture allocator uses the mirrored pool reported by DRM.
    * Softpipe's inherited video_memory and free-memory query instead describe
    * host RAM.  Report the addressable texture budget used by GL applications
    * and decline free-memory extensions until this driver has a pool-aware
    * query; see docs/01-hardware-overview.md section 1.5. */
   if (caps->accelerated && drm_info) {
      caps->video_memory = (unsigned)(drm_info->tex_pool_bytes >> 20);
      caps->query_memory_info = false;
      screen->query_memory_info = NULL;
   }

   /*
    * Wildcat is a fixed-function OpenGL 1.x device.  Softpipe's shader
    * support is an implementation detail used by Mesa's state tracker; it
    * must not become part of the Wildcat API contract.
    */
   caps->legacy_fixed_function_api = true;
   caps->glsl_feature_level = 0;
   caps->glsl_feature_level_compatibility = 0;
   caps->essl_feature_level = 0;
   caps->compute = false;
   caps->npot_textures = false;
   /* The Wildcat sampler has no anisotropic filter mode.  Softpipe's 16x
    * capability must not be exposed while native sampling is enabled. */
   caps->anisotropic_filter = false;
   caps->max_texture_anisotropy = 1.0f;
   /* Counted queries in the inherited softpipe path still include samples
    * from GL meta operations (clear, blit, mipmap) that must not contribute.
    * The native path can only divert ordinary draws, so decline the query
    * and conditional-render contracts until those meta cases are fixed. */
   if (caps->accelerated) {
      caps->occlusion_query = false;
      caps->conditional_render = false;
      caps->conditional_render_inverted = false;
      caps->query_pipeline_statistics = false;
      caps->query_pipeline_statistics_single = false;
      /* These inherited softpipe contracts require public shader programs.
       * Wildcat exposes no shader language: its shaders implement the fixed
       * function API internally. Keep CPU buffer/texture APIs, but do not
       * advertise shader-only sampling, outputs or transform feedback. */
      caps->cull_distance = false;
      caps->max_dual_source_render_targets = 0;
      caps->texture_buffer_objects = false;
      caps->max_texture_gather_components = 0;
      caps->texture_gather_sm5 = false;
      caps->texture_query_lod = false;
      caps->vertex_element_instance_divisor = false;
      caps->max_stream_output_buffers = 0;
      caps->stream_output_pause_resume = false;
      caps->stream_output_interleave_buffers = false;
      caps->query_so_overflow = false;
      caps->max_viewports = 1;
   }
   caps->generate_mipmap = drm_info && drm_info->abi_major == 1 &&
                           drm_info->abi_minor >= 99 &&
                           wildcat_native_mode() != WILDCAT_NATIVE_OFF;

   /* Keep softpipe's stencil export for software blits. The native draw
    * dispatcher diverts shaders that write stencil; simple stencil
    * DrawPixels still gets its explicit native write before shader lowering. */

   /*
    * Do not let softpipe's hidden shader stages inflate Mesa's combined
    * sampler limit.  The fixed-function API and the hardware both have two
    * texture units; glActiveTexture must reject every selector above unit 1.
    */
   struct pipe_shader_caps *shader_caps =
      (struct pipe_shader_caps *)screen->shader_caps;
   for (unsigned sh = 0; sh < MESA_SHADER_MESH_STAGES; sh++) {
      shader_caps[sh].max_texture_samplers = 0;
      shader_caps[sh].max_sampler_views = 0;
   }
   shader_caps[MESA_SHADER_FRAGMENT].max_texture_samplers = 2;
   shader_caps[MESA_SHADER_FRAGMENT].max_sampler_views = 2;

   /*
    * The vendor driver exposes OpenGL 1.3 and does not advertise ARB_shadow.
    * Mesa uses texture-shadow support as the gate for both GL 1.4 and 1.5,
    * so do not inherit softpipe's implementation before those versions have
    * been audited for Wildcat.
    */
   caps->texture_shadow_map = false;

   /*
    * The sampler learns a texture's extents from the 0x62 unit's
    * configuration word, and wc3c_tex_extent_valid() (wildcat_3d_client.h)
    * accepts only a power of two up to 2048 in each dimension -- that is the
    * hardware's limit, not a driver choice.
    *
    * Softpipe's inherited 65536 is therefore a claim this driver cannot honour:
    * a texture above 2048 can never be sampled natively, and GL_MAX_TEXTURE_SIZE
    * is what an application sizes its allocations from.  piglit's
    * max-texture-size took it literally and asked the kernel for a 16 GiB
    * mapping (65536 x 65536 x 4), filling the log with __vm_enough_memory
    * failures.  GL 1.3 requires only 64, so 2048 is both honest and ample.
    */
   caps->max_texture_2d_size = 2048;
   caps->max_texture_cube_levels = 12;	/* each face is its own 2D map */
   /*
    * A 3D texture is ONE map, so the per-map upload ceiling bounds it as a
    * volume rather than as an area.  ABI 1.29 raised that ceiling to what the
    * sampler can describe -- 2048 x 2048 x 4 = 16 MiB -- which a 3D texture
    * reaches at 128 (128^3 x 4 = 8 MiB; 256^3 x 4 = 64 MiB does not fit).
    *
    * Claiming 2048 here is what made piglit's max-texture-size ask the host for
    * a 1024 x 1024 x 1024 x 16 = 17 GiB mapping and fill the kernel log with
    * __vm_enough_memory failures -- the one dmesg-warn in every curated run.
    * GL 1.2 requires only 16.
    */
   caps->max_texture_3d_levels = 8;	/* 128 = 1 << 7, so 8 levels */

   wildcat_resource_screen_init(screen);
   wildcat_fence_screen_init(screen);

   return screen;
}
