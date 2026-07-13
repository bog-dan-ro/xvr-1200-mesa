# Copyright 2026 BogDan Vatra
# SPDX-License-Identifier: MIT

files_wildcat = files(
  'wildcat_context.cpp',
  'wildcat_context.h',
  'wildcat_draw.cpp',
  'wildcat_fence.cpp',
  'wildcat_fence.h',
  'wildcat_public.h',
  'wildcat_resource.cpp',
  'wildcat_resource.h',
  'wildcat_screen.cpp',
  'wildcat_screen.h',
  'wildcat_state.cpp',
  'wildcat_transfer.cpp',
)

libwildcat = static_library(
  'wildcat',
  files_wildcat,
  include_directories : [
    inc_include, inc_src, inc_gallium, inc_gallium_aux,
    inc_gallium_drivers, inc_gallium_winsys,
  ],
  gnu_symbol_visibility : 'hidden',
  dependencies : [idep_mesautil],
  override_options : ['cpp_std=c++23'],
)

driver_wildcat = declare_dependency(
  compile_args : '-DGALLIUM_WILDCAT',
  link_with : [libwildcat, libwildcatwinsys],
  dependencies : driver_softpipe,
)
