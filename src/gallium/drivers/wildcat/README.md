# Mesa Wildcat Gallium driver

This driver supports the 3Dlabs Wildcat 4 in the Sun XVR-1200. Native
fixed-function rendering is enabled by default. Gallium's draw module and
softpipe handle states the hardware path cannot represent; LLVM is not
required. The advertised desktop API is OpenGL 1.3 compatibility.

The hardware reference repository describes the implementation in
`docs/13-linux-reference-drivers.md` section 13.6 and the feature ladder in
`docs/14-porting-guide.md` sections 14.9–14.11.

## Rendering and ownership

`wildcat_vbuf.c` recognizes supported fixed-function programs and state.
Hardware transform and lighting is available with `FEATURE_HW_TNL`
(ABI 1.16+). The draw-module backend can also submit transformed vertices
for native rasterization. Points and lines use `FEATURE_POINTS_LINES`;
they are not dropped. Triangles, quads, quad strips and bounded polygons
have native paths. Unsupported primitive/state combinations use the draw
module or softpipe.

`wildcat_cs.c` batches typed command entries and manages textures, targets,
fences and coherence. `wildcat_3d_client.h` is the portable command emitter;
it and `wildcat_cougar_regs.h` are vendored byte-identically from drm-wildcat
and checked by that tree's `make oracle`.

A directly displayed drawable needs the kernel's display-write permission.
Offscreen drawables and render-node clients use owned explicit targets.
Render-node targets are available from ABI 1.56, and render submission from
ABI 1.58. Rendering does not require DRM master; the display server or
compositor retains mode-setting authority. The kernel validates each
command and resource association. See the hardware reference's
`docs/12-buffers-and-presentation.md` section 12.12.1.

Fallback synchronizes native colour/depth/stencil with software resources
as needed. Texture, lighting, fog, clipping, fragment and multisample
support is negotiated from `GET_INFO` feature bits and the active state;
an ABI version alone does not enable every combination.

## Runtime controls

- `WILDCAT_NATIVE=1` is the default native mode, with target and ownership
  checks. `WILDCAT_NATIVE=0` selects the software rendering control.
- `WILDCAT_NATIVE=2` retains a laboratory scanout/stretch override.
- `WILDCAT_HWTL=0` selects CPU transforms while retaining native rasterization.
- `WILDCAT_DUMP_STREAM=1` prints submissions in host word order.
- `WILDCAT_NO_SUBMIT=1` exercises command construction without issuing the
  draw ioctl. drm-wildcat's `tests/check_mesa_draw_stream.py` checks dumps.

The remaining controls are listed in the hardware reference's
`docs/13-linux-reference-drivers.md` section 13.6.8.

## Desktop OpenGL development build

Use a separate build directory. This is the Blade development preset from
the hardware reference's section 13.6.10. GLVND is enabled so GLX and
EGL/OpenGL clients resolve the same development Mesa libraries:

```sh
meson setup b-wildcat/ \
  -Dbuildtype=debugoptimized -Db_ndebug=true \
  -Dgallium-drivers=softpipe,wildcat -Dvulkan-drivers= -Dvulkan-layers= \
  -Dplatforms=x11,wayland -Dglx=dri -Dglvnd=enabled \
  -Degl=enabled -Dgbm=enabled -Dopengl=true \
  -Dgles1=disabled -Dgles2=disabled \
  -Dllvm=disabled -Dgallium-va=disabled -Dvideo-codecs= \
  -Dbuild-tests=false -Dtools= -Dvalgrind=disabled -Dlibunwind=disabled
meson compile -C b-wildcat/ -j2
```

Wildcat links its required softpipe fallback internally. Listing `softpipe`
also builds a separately selectable software driver. Run clients with
`meson devenv -C b-wildcat/` to select the development libraries. In the
Blade workspace, `bench/mesa-run.sh` selects this tree; pass an absolute
client path because the wrapper changes directory. Keep experimental
installs in a staging prefix.

The sources are C. The draw and softpipe interfaces used by the backend
cannot be compiled as C++. NIR and shared `libglsl` helpers still build
because Mesa lowers fixed-function lighting, texture combiners and fog to
internal programs for recognition or software execution. These dependencies
do not expose application GLSL, ARB programs, GLES2 or Vulkan support.
