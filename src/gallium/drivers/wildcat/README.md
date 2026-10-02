# Mesa Wildcat Gallium driver

This directory contains the Gallium driver for the 3Dlabs Wildcat 4 used by
the Sun XVR-1200.  The current bootstrap uses softpipe for rendering and the
generic KMS dumb-buffer winsys for presentation.  It does not use LLVM.  The
Wildcat screen, context, resource, draw, transfer, state, and fence boundaries
are separate so that native command submission can replace the software paths
incrementally.

## The native draw path

`WILDCAT_NATIVE=1` replaces softpipe's rasterize stage with
`wildcat_vbuf.c`, a draw-module `vbuf_render` backend, and emits Wildcat
command streams through `wildcat_cs.c` and the vendored
`wildcat_3d_client.h` emitter.  `WILDCAT_NATIVE` unset leaves the softpipe
bootstrap completely untouched.

`draw_vbo` itself is not intercepted.  Gallium hands a driver pre-transform
vertex buffers plus a vertex shader, and the hardware needs finished
positions; the draw module's `vbuf_render` interface is exactly that hand-off
point, and softpipe already feeds it.  So the whole change is *where* the draw
module sends its output.

Consequences worth knowing:

- `need_pipeline()` returns true unconditionally, which forces every primitive
  through the draw pipeline.  Fans, strips and quads are therefore decomposed
  into triangle lists by the draw module at no driver cost, and only
  TRIANGLES/LINES/POINTS reach the backend.  Lines and points are dropped for
  now, with one warning.
- Immediate mode, vertex arrays and `glDrawElements` all arrive in the same
  shape, so indexed drawing needs no separate path: indices are expanded when
  packing the primitive packet, which is what the hardware's packed-vertex mode
  wants anyway.
- The kernel's render target is whatever the CRTC is displaying, and it
  validates the client viewport's window-extent word against it, so the target
  is not the driver's to choose.  `WILDCAT_NATIVE=1` refuses to draw when the
  bound framebuffer is a different size; `WILDCAT_NATIVE=2` renders to the
  screen anyway, which is a bring-up override, not a supported mode.
- `DRM_IOCTL_WILDCAT_SUBMIT` is DRM master only, so the process that draws must
  be the process that set the mode.

Debug knobs: `WILDCAT_DUMP_STREAM=1` prints each submission in host word
order, and `WILDCAT_NO_SUBMIT=1` stops short of the ioctl so the whole draw
path can be exercised without touching the engine.  The dump is checked by
`drm-wildcat/tests/check_mesa_draw_stream.py`.

## Supported desktop OpenGL build

Use a dedicated build directory so an existing Mesa configuration is not
overwritten.  The only user-visible 3D API currently claimed by Wildcat is
desktop OpenGL 1.x compatibility; the bootstrap is capped at OpenGL 1.3.
This preset enables X11/GLX plus EGL/GBM for desktop-GL and direct DRM/KMS
testing, while excluding shader, GLES, compute, video, Wayland, and Vulkan
frontends:

```sh
meson setup b-wildcat/ \
  --buildtype=debug \
  -Dauto_features=disabled \
  -Dllvm=disabled \
  -Ddraw-use-llvm=false \
  -Dgallium-drivers=wildcat \
  -Dvulkan-drivers=[] \
  -Dplatforms=x11 \
  -Dopengl=true \
  -Dglx=dri \
  -Degl=enabled \
  -Dgbm=enabled \
  -Dgles1=disabled \
  -Dgles2=disabled \
  -Dvideo-codecs=[] \
  -Dgallium-va=disabled \
  -Dgallium-mediafoundation=disabled \
  -Dgallium-rusticl=false \
  -Dgallium-extra-hud=false \
  -Dshader-cache=disabled \
  -Dxmlconfig=disabled \
  -Dglvnd=disabled \
  -Dperfetto=false \
  -Dtools=[] \
  -Dbuild-tests=false
```

`wildcat` builds the required softpipe library internally.  Do not add
`softpipe` to `-Dgallium-drivers` unless a separately selectable softpipe DRI
driver is also wanted.  Softpipe's internal shaders implement Mesa's
fixed-function lowering; they are not exposed as Wildcat GLSL, ARB program,
or GLES2 support.  The Wildcat sources are C: the Gallium draw and softpipe
headers a `vbuf_render` backend includes cannot be compiled as C++.

Build with a conservative job count on the Blade:

```sh
meson compile -C b-wildcat/ -j2
```

After changing setup options, use the same command with `--reconfigure`:

```sh
meson setup --reconfigure b-wildcat/ \
  -Dgallium-drivers=wildcat
```

## Smallest Blade iteration build

For the fastest edit/build loop, use the full setup command but disable EGL
and GBM.  This retains only X11 desktop OpenGL through GLX/DRI:

```sh
  -Degl=disabled \
  -Dgbm=disabled
```

The EGL/GBM path is useful for direct DRM/KMS tests with a desktop OpenGL
context.  Wayland is not enabled because the normal Wayland renderer path
requires a programmable API.  It can be reconsidered only after the firmware
ISA has been checked and a shader strategy exists.

## Why each non-default option is present

- `auto_features=disabled` prevents optional host libraries from silently
  increasing the dependency set.
- `llvm=disabled` and `draw-use-llvm=false` keep all JIT/LLVM code out.
- `gallium-drivers=wildcat` builds Wildcat plus its private softpipe fallback.
- `vulkan-drivers=[]` and `video-codecs=[]` exclude unrelated GPU stacks.
- `platforms=x11`, `opengl=true`, and `glx=dri` provide the target desktop
  OpenGL 1.x DRI path.
- `egl=enabled` and `gbm=enabled` retain a small direct DRM/KMS test path;
  they do not imply GLES support.
- `gles1=disabled` and `gles2=disabled` keep the advertised API and build
  outputs aligned with the desktop OpenGL 1.x goal.
- The VA, Media Foundation, Rusticl, HUD, shader cache, driconf, GLVND,
  Perfetto, tools, and tests switches remove facilities that are not required
  for Wildcat graphics bring-up.

Do not enable GLES2, GLSL, ARB vertex/fragment programs, or Vulkan merely
because the bootstrap renderer can execute Mesa's internal shaders.  Wildcat
is treated as fixed-function hardware until firmware analysis demonstrates
that its ISA is programmable enough to support a real shader implementation.

## Why NIR and libglsl still build

NIR is required even though applications cannot submit shaders.  Modern Mesa
generates internal vertex and fragment programs for lighting, texture
combiners, fog, and the other fixed-function state, converts those programs to
NIR, applies NIR lowering, and lets softpipe translate the result to TGSI.

Mesa's `libglsl` currently also contains shared `gl_nir_*` helpers used by
that internal path, including NIR optimization, image lowering, point-size
insertion, and built-in uniform handling.  Mesa 26.1 has no supported Meson
switch that separates those helpers from the GLSL parser and linker, so
removing `libglsl` wholesale breaks `libmesa`.  The user-visible GLSL API is
still disabled by the Wildcat capability mask.  Trimming the unused parser
would require a separately tested Mesa library split and is intentionally not
part of the Blade build preset.

Keep experimental installs outside the system Mesa prefix.  For example, a
staged install can be produced without touching `/usr`:

```sh
DESTDIR="$PWD/wildcat-stage" meson install -C b-wildcat/
```
