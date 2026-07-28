/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#ifndef WILDCAT_VBUF_H
#define WILDCAT_VBUF_H

struct pipe_context;

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native draw modes, selected by the WILDCAT_NATIVE environment variable.
 *
 * OFF leaves the softpipe bootstrap completely untouched, so the default build
 * behaves exactly as before this backend existed.
 */
enum wildcat_native_mode {
   WILDCAT_NATIVE_OFF = 0,
   /* Emit hardware packets only when the bound framebuffer is the same size as
    * the live scanout, which is the surface the kernel binds as the render
    * target.  Any other framebuffer is refused, loudly. */
   WILDCAT_NATIVE_ON = 1,
   /* Emit regardless of the bound framebuffer.  A bring-up override: the
    * result lands in the scanout, not in the framebuffer GL believes in. */
   WILDCAT_NATIVE_FORCE = 2,
};

enum wildcat_native_mode wildcat_native_mode(void);

/* Replace the softpipe rasterize stage with a draw-module vbuf_render backend
 * that emits Wildcat command streams.  No-op when the native mode is OFF. */
void wildcat_vbuf_install(struct pipe_context *context);

#ifdef __cplusplus
}
#endif

#endif
