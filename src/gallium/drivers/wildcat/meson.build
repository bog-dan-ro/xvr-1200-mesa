# Copyright 2026 BogDan Vatra
# SPDX-License-Identifier: MIT

files_wildcat = files(
  'wildcat_3d_client.h',
  'wildcat_context.c',
  'wildcat_context.h',
  'wildcat_cougar_regs.h',
  'wildcat_cs.c',
  'wildcat_cs.h',
  'wildcat_draw.c',
  'wildcat_fence.c',
  'wildcat_fence.h',
  'wildcat_public.h',
  'wildcat_resource.c',
  'wildcat_resource.h',
  'wildcat_screen.c',
  'wildcat_screen.h',
  'wildcat_state.c',
  'wildcat_transfer.c',
  'wildcat_vbuf.c',
  'wildcat_vbuf.h',
)

wildcat_c_args = []
if meson.project_version().version_compare('>= 26.2')
  wildcat_c_args += '-DWILDCAT_DRAW_RUN_LINEAR_TAKES_CTX'
endif

libwildcat = static_library(
  'wildcat',
  files_wildcat,
  include_directories : [
    inc_include, inc_src, inc_gallium, inc_gallium_aux,
    inc_gallium_drivers, inc_gallium_winsys,
  ],
  c_args : wildcat_c_args,
  gnu_symbol_visibility : 'hidden',
  dependencies : [idep_mesautil, idep_nir, dep_libdrm, dep_xvr1200_drm],
)

driver_wildcat = declare_dependency(
  compile_args : '-DGALLIUM_WILDCAT',
  link_with : [libwildcat, libwildcatwinsys],
  dependencies : driver_softpipe,
)
