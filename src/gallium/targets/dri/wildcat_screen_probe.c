/*
 * Copyright 2026 BogDan Vatra
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "pipe-loader/pipe_loader.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"

static const char *
device_type_name(enum pipe_loader_device_type type)
{
   switch (type) {
   case PIPE_LOADER_DEVICE_SOFTWARE:
      return "software";
   case PIPE_LOADER_DEVICE_PCI:
      return "pci";
   case PIPE_LOADER_DEVICE_PLATFORM:
      return "platform";
   default:
      return "unknown";
   }
}

int
main(int argc, char **argv)
{
   const char *node = argc > 1 ? argv[1] : "/dev/dri/card0";
   struct pipe_loader_device *dev = NULL;
   struct pipe_context *context = NULL;
   struct pipe_screen *screen = NULL;
   int ret = 1;
   int fd;

   fd = open(node, O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      fprintf(stderr, "open %s: %s\n", node, strerror(errno));
      return 1;
   }

   if (!pipe_loader_drm_probe_fd(&dev, fd, false)) {
      fprintf(stderr, "pipe-loader failed to probe %s\n", node);
      goto out;
   }

   printf("node=%s driver=%s type=%s", node, dev->driver_name,
          device_type_name(dev->type));
   if (dev->type == PIPE_LOADER_DEVICE_PCI)
      printf(" pci=%04x:%04x", dev->u.pci.vendor_id,
             dev->u.pci.chip_id);
   putchar('\n');

   screen = pipe_loader_create_screen(dev, false);
   if (!screen) {
      fprintf(stderr, "pipe-loader failed to create the Wildcat screen\n");
      goto out;
   }

   printf("screen=%s\n", screen->get_name(screen));
   printf("vendor=%s device_vendor=%s accelerated=%d pci=%04x:%04x",
          screen->get_vendor(screen), screen->get_device_vendor(screen),
          screen->caps.accelerated, screen->caps.vendor_id,
          screen->caps.device_id);
   if (screen->get_screen_fd)
      printf(" screen_fd=%d", screen->get_screen_fd(screen));
   putchar('\n');

   context = screen->context_create(screen, NULL, 0);
   if (!context) {
      fprintf(stderr, "Wildcat screen failed to create a pipe context\n");
      goto out;
   }

   puts("context=ok");
   ret = 0;

out:
   if (context)
      context->destroy(context);
   if (screen)
      screen->destroy(screen);
   if (dev)
      pipe_loader_release(&dev, 1);
   close(fd);
   return ret;
}
