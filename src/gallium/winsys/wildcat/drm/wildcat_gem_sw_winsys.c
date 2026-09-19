/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 *
 * A sw_winsys that allocates through the Wildcat render-safe GEM ABI instead
 * of KMS dumb buffers.
 *
 * Why this exists.  The generic kms-dri winsys allocates every display target
 * with DRM_IOCTL_MODE_CREATE_DUMB, which is a KMS ioctl and which a render node
 * refuses by construction -- not because of who holds master.  That is the
 * first thing an EGL Wayland client hits on this driver:
 *
 *   KMS: DRM_IOCTL_MODE_CREATE_DUMB failed: Permission denied
 *
 * ABI 1.56 added bounded, file-owned shmem GEM create and mmap-offset ioctls
 * with DRM_RENDER_ALLOW, and standard PRIME export/import on top of them.  This
 * winsys is those three calls in the shape sw_winsys wants.
 *
 * Deliberately narrower than kms-dri:
 *
 *   - single plane only.  The first accelerated-client contract is one plane at
 *     offset 0 with an implicit/linear modifier; multi-plane formats are a
 *     non-goal until that is proven.
 *   - no displaytarget_display.  A render node never presents -- the loader's
 *     window-system copy does that -- so the hook asserts rather than pretending.
 *   - no scanout assumptions.  Nothing here asks KMS anything, which is the
 *     whole point.  Note that WINSYS_HANDLE_TYPE_KMS is NOT such an assumption:
 *     it is a GEM handle on this file, and the loader needs it.
 */

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xf86drm.h>

#include "util/log.h"
#include "util/compiler.h"
#include "util/format/u_format.h"
#include "drm-uapi/drm_fourcc.h"
#include "util/list.h"
#include "util/simple_mtx.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "pipe/p_state.h"

#include "frontend/sw_winsys.h"
#include "frontend/drm_driver.h"

#include <wildcat_drm.h>

#include "wildcat_drm_public.h"

/*
 * Row alignment.  The kernel's GEM create takes a size and nothing else, so the
 * stride is ours to choose; 64 bytes matches what the driver's own render-node
 * test allocates and keeps a row a whole number of cache lines on this CPU.
 */
#define WILDCAT_GEM_STRIDE_ALIGN 64u

struct wildcat_gem_dt {
   enum pipe_format format;
   unsigned width, height, stride;
   uint64_t size;
   uint32_t handle;

   void *mapped;
   void *ro_mapped;
   int map_count;
   int ref_count;

   struct list_head link;
   simple_mtx_t map_lock;
};

struct wildcat_gem_winsys {
   struct sw_winsys base;
   int fd;
   struct list_head bo_list;
   simple_mtx_t bo_lock;
};

static inline struct wildcat_gem_winsys *
wildcat_gem_winsys(struct sw_winsys *ws)
{
   return (struct wildcat_gem_winsys *)ws;
}

static inline struct wildcat_gem_dt *
wildcat_gem_dt(struct sw_displaytarget *dt)
{
   return (struct wildcat_gem_dt *)dt;
}

static void
wildcat_gem_close(int fd, uint32_t handle)
{
   struct drm_gem_close close_req = { .handle = handle };

   drmIoctl(fd, DRM_IOCTL_GEM_CLOSE, &close_req);
}

static bool
wildcat_gem_format_supported(struct sw_winsys *ws, unsigned tex_usage,
                             enum pipe_format format)
{
   /* One plane, 32 bits per pixel: the narrow first contract (XR24/AR24 and
    * their byte-order twins).  Anything else falls back rather than silently
    * allocating something the compositor cannot import. */
   return util_format_get_num_planes(format) == 1 &&
          util_format_get_blocksizebits(format) == 32;
}

static struct sw_displaytarget *
wildcat_gem_dt_create(struct sw_winsys *ws, unsigned tex_usage,
                      enum pipe_format format, unsigned width, unsigned height,
                      unsigned alignment, const void *front_private,
                      unsigned *stride)
{
   struct wildcat_gem_winsys *wgw = wildcat_gem_winsys(ws);
   struct drm_wildcat_gem_create create = { 0 };
   struct wildcat_gem_dt *dt;
   unsigned row;

   if (!wildcat_gem_format_supported(ws, tex_usage, format))
      return NULL;

   dt = CALLOC_STRUCT(wildcat_gem_dt);
   if (!dt)
      return NULL;

   row = align(width * (util_format_get_blocksizebits(format) / 8),
               MAX2(alignment, WILDCAT_GEM_STRIDE_ALIGN));

   dt->format = format;
   dt->width = width;
   dt->height = height;
   dt->stride = row;
   dt->mapped = MAP_FAILED;
   dt->ro_mapped = MAP_FAILED;
   dt->ref_count = 1;
   simple_mtx_init(&dt->map_lock, mtx_plain);

   create.size = (uint64_t)row * height;
   if (drmIoctl(wgw->fd, DRM_IOCTL_WILDCAT_GEM_CREATE, &create)) {
      fprintf(stderr,
              "wildcat: GEM_CREATE of %ux%u (%llu bytes) failed: %s\n",
              width, height, (unsigned long long)create.size, strerror(errno));
      simple_mtx_destroy(&dt->map_lock);
      FREE(dt);
      return NULL;
   }

   /* The kernel rounds up to whole pages and reports what it gave. */
   dt->size = create.size;
   dt->handle = create.handle;

   simple_mtx_lock(&wgw->bo_lock);
   list_add(&dt->link, &wgw->bo_list);
   simple_mtx_unlock(&wgw->bo_lock);

   *stride = row;
   return (struct sw_displaytarget *)dt;
}

static void
wildcat_gem_dt_destroy(struct sw_winsys *ws, struct sw_displaytarget *sdt)
{
   struct wildcat_gem_winsys *wgw = wildcat_gem_winsys(ws);
   struct wildcat_gem_dt *dt = wildcat_gem_dt(sdt);

   simple_mtx_lock(&wgw->bo_lock);
   if (--dt->ref_count > 0) {
      simple_mtx_unlock(&wgw->bo_lock);
      return;
   }
   list_del(&dt->link);
   simple_mtx_unlock(&wgw->bo_lock);

   if (dt->mapped != MAP_FAILED)
      munmap(dt->mapped, dt->size);
   if (dt->ro_mapped != MAP_FAILED)
      munmap(dt->ro_mapped, dt->size);
   wildcat_gem_close(wgw->fd, dt->handle);
   simple_mtx_destroy(&dt->map_lock);
   FREE(dt);
}

static void *
wildcat_gem_dt_map(struct sw_winsys *ws, struct sw_displaytarget *sdt,
                   unsigned flags)
{
   struct wildcat_gem_winsys *wgw = wildcat_gem_winsys(ws);
   struct wildcat_gem_dt *dt = wildcat_gem_dt(sdt);
   struct drm_wildcat_gem_mmap_offset map = { .handle = dt->handle };
   void **slot;
   int prot;

   simple_mtx_lock(&dt->map_lock);

   prot = (flags == PIPE_MAP_READ) ? PROT_READ : (PROT_READ | PROT_WRITE);
   slot = (flags == PIPE_MAP_READ) ? &dt->ro_mapped : &dt->mapped;

   if (*slot == MAP_FAILED) {
      void *tmp;

      if (drmIoctl(wgw->fd, DRM_IOCTL_WILDCAT_GEM_MMAP_OFFSET, &map)) {
         simple_mtx_unlock(&dt->map_lock);
         return NULL;
      }
      tmp = mmap(NULL, dt->size, prot, MAP_SHARED, wgw->fd, map.offset);
      if (tmp == MAP_FAILED) {
         simple_mtx_unlock(&dt->map_lock);
         return NULL;
      }
      *slot = tmp;
   }

   dt->map_count++;
   simple_mtx_unlock(&dt->map_lock);
   return *slot;
}

static void
wildcat_gem_dt_unmap(struct sw_winsys *ws, struct sw_displaytarget *sdt)
{
   struct wildcat_gem_dt *dt = wildcat_gem_dt(sdt);

   /* Keep the mapping cached like kms-dri does: a display target is mapped and
    * unmapped every frame, and re-mmapping it each time is pure syscall. */
   simple_mtx_lock(&dt->map_lock);
   if (dt->map_count > 0)
      dt->map_count--;
   simple_mtx_unlock(&dt->map_lock);
}

static struct sw_displaytarget *
wildcat_gem_dt_from_handle(struct sw_winsys *ws,
                           const struct pipe_resource *templ,
                           struct winsys_handle *whandle, unsigned *stride)
{
   struct wildcat_gem_winsys *wgw = wildcat_gem_winsys(ws);
   struct wildcat_gem_dt *dt;
   uint32_t handle = 0;

   /*
    * PRIME only.  A KMS handle means someone is still assuming the display
    * path, which is exactly what this winsys exists to stop doing.
    *
    * Every refusal here surfaces as GL_INVALID_OPERATION from
    * glEGLImageTargetTexture2DOES with nothing to say which one it was, so say
    * it: an unexplained 0x502 on a dma-buf import cost a long detour through
    * the compositor before the fault was found to be on this side at all.
    */
   if (whandle->type != WINSYS_HANDLE_TYPE_FD) {
      mesa_logw("wildcat: dma-buf import refused: handle type %u is not PRIME\n",
                whandle->type);
      return NULL;
   }
   if (whandle->offset != 0 || whandle->plane != 0) {
      mesa_logw("wildcat: dma-buf import refused: offset %u plane %u, only 0/0 "
                "is supported\n", whandle->offset, whandle->plane);
      return NULL;
   }

   if (drmPrimeFDToHandle(wgw->fd, (int)whandle->handle, &handle)) {
      mesa_logw("wildcat: dma-buf import refused: PrimeFDToHandle(%d): %s\n",
                (int)whandle->handle, strerror(errno));
      return NULL;
   }

   simple_mtx_lock(&wgw->bo_lock);
   list_for_each_entry(struct wildcat_gem_dt, dt, &wgw->bo_list, link) {
      if (dt->handle == handle) {
         dt->ref_count++;
         simple_mtx_unlock(&wgw->bo_lock);
         *stride = dt->stride;
         return (struct sw_displaytarget *)dt;
      }
   }
   simple_mtx_unlock(&wgw->bo_lock);

   dt = CALLOC_STRUCT(wildcat_gem_dt);
   if (!dt)
      return NULL;

   dt->format = templ->format;
   dt->width = templ->width0;
   dt->height = templ->height0;
   dt->stride = whandle->stride;
   dt->size = (uint64_t)whandle->stride * templ->height0;
   dt->handle = handle;
   dt->mapped = MAP_FAILED;
   dt->ro_mapped = MAP_FAILED;
   dt->ref_count = 1;
   simple_mtx_init(&dt->map_lock, mtx_plain);

   simple_mtx_lock(&wgw->bo_lock);
   list_add(&dt->link, &wgw->bo_list);
   simple_mtx_unlock(&wgw->bo_lock);

   *stride = dt->stride;
   return (struct sw_displaytarget *)dt;
}

static bool
wildcat_gem_dt_get_handle(struct sw_winsys *ws, struct sw_displaytarget *sdt,
                          struct winsys_handle *whandle)
{
   struct wildcat_gem_winsys *wgw = wildcat_gem_winsys(ws);
   struct wildcat_gem_dt *dt = wildcat_gem_dt(sdt);
   int fd;

   whandle->stride = dt->stride;
   whandle->offset = 0;
   /*
    * The buffer is linear by construction -- this winsys allocates a plain
    * shmem GEM with a stride it chose itself.  Saying so is not optional: the
    * dmabuf path carries the modifier to the compositor, and an unset one is
    * not "linear", it is garbage.
    */
   whandle->modifier = DRM_FORMAT_MOD_LINEAR;

   switch (whandle->type) {
   case WINSYS_HANDLE_TYPE_KMS:
      /*
       * WINSYS_HANDLE_TYPE_KMS is a GEM handle on this DRM file.  It is NOT a
       * statement about scanout, which is what an earlier version of this
       * function assumed when it refused the request "on principle" -- and
       * that refusal was enough to fail eglSwapBuffers with EGL_BAD_ALLOC,
       * because the loader asks for exactly this when it builds the buffer it
       * hands the compositor.  kms-dri answers it the same way.
       */
      whandle->handle = dt->handle;
      return true;
   case WINSYS_HANDLE_TYPE_FD:
      if (drmPrimeHandleToFD(wgw->fd, dt->handle, DRM_CLOEXEC | DRM_RDWR, &fd))
         return false;
      whandle->handle = (unsigned)fd;
      return true;
   default:
      return false;
   }
}

static void
wildcat_gem_dt_display(struct sw_winsys *ws, struct sw_displaytarget *dt,
                       void *context_private, unsigned nboxes,
                       struct pipe_box *box)
{
   /* A render node never presents; the loader's window-system copy does. */
   assert(0);
}

static int
wildcat_gem_get_fd(struct sw_winsys *ws)
{
   return wildcat_gem_winsys(ws)->fd;
}

static void
wildcat_gem_winsys_destroy(struct sw_winsys *ws)
{
   struct wildcat_gem_winsys *wgw = wildcat_gem_winsys(ws);

   simple_mtx_destroy(&wgw->bo_lock);
   FREE(wgw);
}

struct sw_winsys *
wildcat_gem_create_winsys(int fd)
{
   struct wildcat_gem_winsys *wgw = CALLOC_STRUCT(wildcat_gem_winsys);

   if (!wgw)
      return NULL;

   wgw->fd = fd;
   list_inithead(&wgw->bo_list);
   simple_mtx_init(&wgw->bo_lock, mtx_plain);

   wgw->base.destroy = wildcat_gem_winsys_destroy;
   wgw->base.get_fd = wildcat_gem_get_fd;
   wgw->base.is_displaytarget_format_supported = wildcat_gem_format_supported;
   wgw->base.displaytarget_create = wildcat_gem_dt_create;
   wgw->base.displaytarget_destroy = wildcat_gem_dt_destroy;
   wgw->base.displaytarget_from_handle = wildcat_gem_dt_from_handle;
   wgw->base.displaytarget_get_handle = wildcat_gem_dt_get_handle;
   wgw->base.displaytarget_map = wildcat_gem_dt_map;
   wgw->base.displaytarget_unmap = wildcat_gem_dt_unmap;
   wgw->base.displaytarget_display = wildcat_gem_dt_display;

   return &wgw->base;
}
