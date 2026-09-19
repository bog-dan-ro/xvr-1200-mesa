# Copyright © 2026 BogDan Vatra <bogdan@kde.org>
# SPDX-License-Identifier: MIT

libwildcatwinsys = static_library(
  'wildcatwinsys',
  files('wildcat_drm_winsys.c', 'wildcat_gem_sw_winsys.c',
        'wildcat_drm_public.h'),
  include_directories : [
    inc_include, inc_src, inc_gallium, inc_gallium_aux,
    inc_gallium_drivers, inc_gallium_winsys,
  ],
  gnu_symbol_visibility : 'hidden',
  dependencies : [dep_libdrm, idep_mesautil, dep_xvr1200_drm],
)
