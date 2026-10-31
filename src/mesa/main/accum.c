/*
 * Mesa 3-D graphics library
 *
 * Copyright (C) 1999-2005  Brian Paul   All Rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */

#include "util/glheader.h"
#include "accum.h"
#include "condrender.h"
#include "context.h"
#include "format_unpack.h"
#include "format_pack.h"
#include "framebuffer.h"
#include "renderbuffer.h"
#include "macros.h"
#include "state.h"
#include "mtypes.h"
#include "api_exec_decl.h"

/* The native store cannot be read back.  Keep the inputs to successful native
 * operations and replay them into the signed-16 buffer only when the native
 * path becomes unavailable.  Source colours are captured at call time: a
 * later colour clear or draw must not change an earlier LOAD/ACCUM input. */
struct gl_accum_journal {
   struct gl_accum_journal *next;
   GLenum op;
   GLfloat value;
   GLint x, y, width, height;
   GLshort clear[4];
   GLshort *source;
   size_t bytes;
};

#define ACCUM_JOURNAL_MAX_BYTES (32u * 1024u * 1024u)
#define ACCUM_JOURNAL_MAX_OPS 64u

static mesa_format
accum_color_format(const struct gl_context *ctx,
                   const struct gl_renderbuffer *rb)
{
   /* A winsys renderbuffer can be sRGB-capable while its texture stores
    * ordinary linear bytes.  Honour the framebuffer sRGB enable, as the
    * Gallium surface selection does. */
   return ctx->Color.sRGBEnabled ? rb->Format :
          _mesa_get_srgb_format_linear(rb->Format);
}

void
_mesa_discard_accum_journal(struct gl_renderbuffer *rb)
{
   struct gl_accum_journal *entry = rb->AccumJournal;

   while (entry) {
      struct gl_accum_journal *next = entry->next;
      free(entry->source);
      free(entry);
      entry = next;
   }
   rb->AccumJournal = NULL;
}

static GLboolean
accum_journal_materialize(struct gl_context *ctx, struct gl_renderbuffer *rb)
{
   struct gl_accum_journal *entry;
   GLint stride;

   if (!rb->AccumJournal)
      return GL_TRUE;
   if (!rb->software || !rb->data || rb->Format != MESA_FORMAT_RGBA_SNORM16) {
      _mesa_error(ctx, GL_OUT_OF_MEMORY, "glAccum(journal replay)");
      return GL_FALSE;
   }

   stride = _mesa_format_row_stride(rb->Format, rb->Width);
   for (entry = rb->AccumJournal; entry; entry = entry->next) {
      for (GLint j = 0; j < entry->height; j++) {
         GLshort *acc = (GLshort *)((GLubyte *)rb->data +
                                    (entry->y + j) * stride) + entry->x * 4;

         switch (entry->op) {
         case 0: /* accumulation clear */
            for (GLint i = 0; i < entry->width; i++)
               memcpy(acc + i * 4, entry->clear, sizeof(entry->clear));
            break;
         case GL_LOAD:
            memcpy(acc, entry->source + (size_t)j * entry->width * 4,
                   (size_t)entry->width * 4 * sizeof(GLshort));
            break;
         case GL_ACCUM:
            for (GLint i = 0; i < entry->width * 4; i++)
               acc[i] += entry->source[(size_t)j * entry->width * 4 + i];
            break;
         case GL_MULT:
            for (GLint i = 0; i < entry->width * 4; i++)
               acc[i] = (GLshort)(acc[i] * entry->value);
            break;
         case GL_ADD: {
            const GLshort incr = (GLshort)(entry->value * 32767.0f);
            for (GLint i = 0; i < entry->width * 4; i++)
               acc[i] += incr;
            break;
         }
         default:
            UNREACHABLE("invalid accumulation journal operation");
         }
      }
   }
   _mesa_discard_accum_journal(rb);
   return GL_TRUE;
}

static struct gl_accum_journal *
accum_journal_prepare(struct gl_context *ctx, GLenum op, GLfloat value,
                      const GLfloat clear_color[4], GLint x, GLint y,
                      GLint width, GLint height)
{
   struct gl_accum_journal *entry = calloc(1, sizeof(*entry));
   struct gl_renderbuffer *color_rb;
   GLubyte *color_map;
   GLint color_stride;
   GLfloat (*rgba)[4];
   const GLfloat scale = value * 32767.0f;

   if (!entry)
      return NULL;
   entry->op = op;
   entry->value = value;
   entry->x = x;
   entry->y = y;
   entry->width = width;
   entry->height = height;
   if (op == 0) {
      for (unsigned i = 0; i < 4; i++)
         UNCLAMPED_FLOAT_TO_SHORT(entry->clear[i], clear_color[i]);
   }
   if (op != GL_LOAD && op != GL_ACCUM)
      return entry;

   color_rb = ctx->ReadBuffer->_ColorReadBuffer;
   if (!color_rb || width <= 0 || height <= 0 ||
       (size_t)width > SIZE_MAX / (size_t)height / 4 / sizeof(GLshort))
      goto fail;
   entry->bytes = (size_t)width * height * 4 * sizeof(GLshort);
   if (entry->bytes > ACCUM_JOURNAL_MAX_BYTES)
      goto fail;
   entry->source = malloc(entry->bytes);
   rgba = malloc((size_t)width * sizeof(*rgba));
   if (!entry->source || !rgba) {
      free(rgba);
      goto fail;
   }
   _mesa_map_renderbuffer(ctx, color_rb, x, y, width, height,
                          GL_MAP_READ_BIT, &color_map, &color_stride,
                          ctx->DrawBuffer->FlipY);
   if (!color_map) {
      free(rgba);
      goto fail;
   }
   for (GLint j = 0; j < height; j++) {
      GLshort *source = entry->source + (size_t)j * width * 4;

      _mesa_unpack_rgba_row(accum_color_format(ctx, color_rb), width,
                            color_map, rgba);
      for (GLint i = 0; i < width; i++)
         for (unsigned c = 0; c < 4; c++)
            source[i * 4 + c] = (GLshort)(rgba[i][c] * scale);
      color_map += color_stride;
   }
   _mesa_unmap_renderbuffer(ctx, color_rb);
   free(rgba);
   return entry;

fail:
   free(entry->source);
   free(entry);
   return NULL;
}

/* 1: native operation committed; 0: use software; -1: replay failed. */
static int
accum_try_native(struct gl_context *ctx, GLenum op, GLfloat value,
                 const GLfloat clear_color[4], GLint x, GLint y,
                 GLint width, GLint height)
{
   struct gl_renderbuffer *rb =
      ctx->DrawBuffer->Attachment[BUFFER_ACCUM].Renderbuffer;
   struct gl_accum_journal *entry = NULL, *tail;
   size_t bytes = 0;
   unsigned count = 0;

   if (op != GL_RETURN && ctx->Driver.Accum && rb->software &&
       rb->Format == MESA_FORMAT_RGBA_SNORM16) {
      entry = accum_journal_prepare(ctx, op, value, clear_color,
                                    x, y, width, height);
      if (entry) {
         for (tail = rb->AccumJournal; tail; tail = tail->next) {
            bytes += tail->bytes;
            count++;
         }
         if (bytes > ACCUM_JOURNAL_MAX_BYTES - entry->bytes ||
             count >= ACCUM_JOURNAL_MAX_OPS) {
            if (!accum_journal_materialize(ctx, rb)) {
               free(entry->source);
               free(entry);
               return -1;
            }
         }
      }
   }
   if (ctx->Driver.Accum && (op == GL_RETURN || entry) &&
       ctx->Driver.Accum(ctx, op, value, clear_color, x, y,
                         width, height, ctx->DrawBuffer->FlipY)) {
      if (entry) {
         if (op == GL_LOAD || op == 0) {
            if (x == 0 && y == 0 && width == rb->Width &&
                height == rb->Height)
               _mesa_discard_accum_journal(rb);
         }
         if (!rb->AccumJournal)
            rb->AccumJournal = entry;
         else {
            for (tail = rb->AccumJournal; tail->next; tail = tail->next)
               ;
            tail->next = entry;
         }
      }
      return 1;
   }
   if (entry) {
      free(entry->source);
      free(entry);
   }
   return accum_journal_materialize(ctx, rb) ? 0 : -1;
}

void GLAPIENTRY
_mesa_ClearAccum( GLfloat red, GLfloat green, GLfloat blue, GLfloat alpha )
{
   GLfloat tmp[4];
   GET_CURRENT_CONTEXT(ctx);

   tmp[0] = CLAMP( red,   -1.0F, 1.0F );
   tmp[1] = CLAMP( green, -1.0F, 1.0F );
   tmp[2] = CLAMP( blue,  -1.0F, 1.0F );
   tmp[3] = CLAMP( alpha, -1.0F, 1.0F );

   if (TEST_EQ_4V(tmp, ctx->Accum.ClearColor))
      return;

   ctx->PopAttribState |= GL_ACCUM_BUFFER_BIT;
   COPY_4FV( ctx->Accum.ClearColor, tmp );
}


/**
 * Clear the accumulation buffer by mapping the renderbuffer and
 * writing the clear color to it.  Called by the driver's implementation
 * of the glClear function.
 */
void
_mesa_clear_accum_buffer(struct gl_context *ctx)
{
   GLuint x, y, width, height;
   GLubyte *accMap;
   GLint accRowStride;
   struct gl_renderbuffer *accRb;
   GLboolean success = GL_FALSE;

   if (!ctx->DrawBuffer)
      return;

   accRb = ctx->DrawBuffer->Attachment[BUFFER_ACCUM].Renderbuffer;
   if (!accRb)
      return;   /* missing accum buffer, not an error */

   _mesa_update_draw_buffer_bounds(ctx, ctx->DrawBuffer);

   /* bounds, with scissor */
   x = ctx->DrawBuffer->_Xmin;
   y = ctx->DrawBuffer->_Ymin;
   width = ctx->DrawBuffer->_Xmax - ctx->DrawBuffer->_Xmin;
   height = ctx->DrawBuffer->_Ymax - ctx->DrawBuffer->_Ymin;

   if (width && height) {
      int native = accum_try_native(ctx, 0, 0.0f, ctx->Accum.ClearColor,
                                    x, y, width, height);
      if (native != 0)
         return;
   }

   _mesa_map_renderbuffer(ctx, accRb, x, y, width, height,
                      GL_MAP_WRITE_BIT, &accMap, &accRowStride,
                      ctx->DrawBuffer->FlipY);

   if (!accMap) {
      _mesa_error(ctx, GL_OUT_OF_MEMORY, "glAccum");
      return;
   }

   if (accRb->Format == MESA_FORMAT_RGBA_SNORM16) {
      GLshort clearR, clearG, clearB, clearA;
      GLuint i, j;

      /* RHEL3 __TCAccumFlush uses nearest-integer signed-15 conversion,
       * including -1.0 -> -32767 rather than generic SNORM16's -32768. */
      UNCLAMPED_FLOAT_TO_SHORT(clearR, ctx->Accum.ClearColor[0]);
      UNCLAMPED_FLOAT_TO_SHORT(clearG, ctx->Accum.ClearColor[1]);
      UNCLAMPED_FLOAT_TO_SHORT(clearB, ctx->Accum.ClearColor[2]);
      UNCLAMPED_FLOAT_TO_SHORT(clearA, ctx->Accum.ClearColor[3]);

      for (j = 0; j < height; j++) {
         GLshort *row = (GLshort *) accMap;

         for (i = 0; i < width; i++) {
            row[i * 4 + 0] = clearR;
            row[i * 4 + 1] = clearG;
            row[i * 4 + 2] = clearB;
            row[i * 4 + 3] = clearA;
         }
         accMap += accRowStride;
      }
      success = GL_TRUE;
   }
   else {
      /* other types someday? */
      _mesa_warning(ctx, "unexpected accum buffer type");
   }

   _mesa_unmap_renderbuffer(ctx, accRb);
   (void)success;
}


/**
 * if (bias)
 *    Accum += value
 * else
 *    Accum *= value
 */
static GLboolean
accum_scale_or_bias(struct gl_context *ctx, GLfloat value,
                    GLint xpos, GLint ypos, GLint width, GLint height,
                    GLboolean bias)
{
   struct gl_renderbuffer *accRb =
      ctx->DrawBuffer->Attachment[BUFFER_ACCUM].Renderbuffer;
   GLubyte *accMap;
   GLint accRowStride;
   GLboolean success = GL_FALSE;

   assert(accRb);

   _mesa_map_renderbuffer(ctx, accRb, xpos, ypos, width, height,
                      GL_MAP_READ_BIT | GL_MAP_WRITE_BIT,
                      &accMap, &accRowStride,
                      ctx->DrawBuffer->FlipY);

   if (!accMap) {
      _mesa_error(ctx, GL_OUT_OF_MEMORY, "glAccum");
      return GL_FALSE;
   }


   if (accRb->Format == MESA_FORMAT_RGBA_SNORM16) {
      const GLshort incr = (GLshort) (value * 32767.0f);
      GLint i, j;
      if (bias) {
         for (j = 0; j < height; j++) {
            GLshort *acc = (GLshort *) accMap;
            for (i = 0; i < 4 * width; i++) {
               acc[i] += incr;
            }
            accMap += accRowStride;
         }
      }
      else {
         /* scale */
         for (j = 0; j < height; j++) {
            GLshort *acc = (GLshort *) accMap;
            for (i = 0; i < 4 * width; i++) {
               acc[i] = (GLshort) (acc[i] * value);
            }
            accMap += accRowStride;
         }
      }
      success = GL_TRUE;
   }
   else {
      /* other types someday? */
   }

   _mesa_unmap_renderbuffer(ctx, accRb);
   return success;
}


/**
 * if (load)
 *    Accum = ColorBuf * value
 * else
 *    Accum += ColorBuf * value
 */
static GLboolean
accum_or_load(struct gl_context *ctx, GLfloat value,
              GLint xpos, GLint ypos, GLint width, GLint height,
              GLboolean load)
{
   struct gl_renderbuffer *accRb =
      ctx->DrawBuffer->Attachment[BUFFER_ACCUM].Renderbuffer;
   struct gl_renderbuffer *colorRb = ctx->ReadBuffer->_ColorReadBuffer;
   GLubyte *accMap, *colorMap;
   GLint accRowStride, colorRowStride;
   GLbitfield mappingFlags;
   GLboolean success = GL_FALSE;

   if (!colorRb) {
      /* no read buffer - OK */
      return GL_FALSE;
   }

   assert(accRb);

   mappingFlags = GL_MAP_WRITE_BIT;
   if (!load) /* if we're accumulating */
      mappingFlags |= GL_MAP_READ_BIT;

   /* Map accum buffer */
   _mesa_map_renderbuffer(ctx, accRb, xpos, ypos, width, height,
                      mappingFlags, &accMap, &accRowStride,
                      ctx->DrawBuffer->FlipY);
   if (!accMap) {
      _mesa_error(ctx, GL_OUT_OF_MEMORY, "glAccum");
      return GL_FALSE;
   }

   /* Map color buffer */
   _mesa_map_renderbuffer(ctx, colorRb, xpos, ypos, width, height,
                      GL_MAP_READ_BIT,
                      &colorMap, &colorRowStride,
                      ctx->DrawBuffer->FlipY);
   if (!colorMap) {
      _mesa_unmap_renderbuffer(ctx, accRb);
      _mesa_error(ctx, GL_OUT_OF_MEMORY, "glAccum");
      return GL_FALSE;
   }

   if (accRb->Format == MESA_FORMAT_RGBA_SNORM16) {
      const GLfloat scale = value * 32767.0f;
      GLint i, j;
      GLfloat (*rgba)[4];

      rgba = malloc(width * 4 * sizeof(GLfloat));
      if (rgba) {
         for (j = 0; j < height; j++) {
            GLshort *acc = (GLshort *) accMap;

            /* read colors from source color buffer */
            _mesa_unpack_rgba_row(accum_color_format(ctx, colorRb), width,
                                  colorMap, rgba);

            if (load) {
               for (i = 0; i < width; i++) {
                  acc[i * 4 + 0] = (GLshort) (rgba[i][RCOMP] * scale);
                  acc[i * 4 + 1] = (GLshort) (rgba[i][GCOMP] * scale);
                  acc[i * 4 + 2] = (GLshort) (rgba[i][BCOMP] * scale);
                  acc[i * 4 + 3] = (GLshort) (rgba[i][ACOMP] * scale);
               }
            }
            else {
               /* accumulate */
               for (i = 0; i < width; i++) {
                  acc[i * 4 + 0] += (GLshort) (rgba[i][RCOMP] * scale);
                  acc[i * 4 + 1] += (GLshort) (rgba[i][GCOMP] * scale);
                  acc[i * 4 + 2] += (GLshort) (rgba[i][BCOMP] * scale);
                  acc[i * 4 + 3] += (GLshort) (rgba[i][ACOMP] * scale);
               }
            }

            colorMap += colorRowStride;
            accMap += accRowStride;
         }

         free(rgba);
         success = GL_TRUE;
      }
      else {
         _mesa_error(ctx, GL_OUT_OF_MEMORY, "glAccum");
      }
   }
   else {
      /* other types someday? */
   }

   _mesa_unmap_renderbuffer(ctx, accRb);
   _mesa_unmap_renderbuffer(ctx, colorRb);
   return success;
}


/**
 * ColorBuffer = Accum * value
 */
static GLboolean
accum_return(struct gl_context *ctx, GLfloat value,
             GLint xpos, GLint ypos, GLint width, GLint height)
{
   struct gl_framebuffer *fb = ctx->DrawBuffer;
   struct gl_renderbuffer *accRb = fb->Attachment[BUFFER_ACCUM].Renderbuffer;
   GLubyte *accMap, *colorMap;
   GLint accRowStride, colorRowStride;
   GLuint buffer;
   GLboolean success = GL_TRUE;

   /* Map accum buffer */
   _mesa_map_renderbuffer(ctx, accRb, xpos, ypos, width, height,
                               GL_MAP_READ_BIT,
                               &accMap, &accRowStride, fb->FlipY);
   if (!accMap) {
      _mesa_error(ctx, GL_OUT_OF_MEMORY, "glAccum");
      return GL_FALSE;
   }


   /* Loop over destination buffers */
   for (buffer = 0; buffer < fb->_NumColorDrawBuffers; buffer++) {
      struct gl_renderbuffer *colorRb = fb->_ColorDrawBuffers[buffer];
      const GLboolean masking = (!GET_COLORMASK_BIT(ctx->Color.ColorMask, buffer, 0) ||
                                 !GET_COLORMASK_BIT(ctx->Color.ColorMask, buffer, 1) ||
                                 !GET_COLORMASK_BIT(ctx->Color.ColorMask, buffer, 2) ||
                                 !GET_COLORMASK_BIT(ctx->Color.ColorMask, buffer, 3));
      GLbitfield mappingFlags = GL_MAP_WRITE_BIT;

      if (masking)
         mappingFlags |= GL_MAP_READ_BIT;

      /* Map color buffer */
      _mesa_map_renderbuffer(ctx, colorRb, xpos, ypos, width, height,
                                  mappingFlags, &colorMap, &colorRowStride,
                                  fb->FlipY);
      if (!colorMap) {
         _mesa_error(ctx, GL_OUT_OF_MEMORY, "glAccum");
         success = GL_FALSE;
         continue;
      }

      if (accRb->Format == MESA_FORMAT_RGBA_SNORM16) {
         const GLfloat scale = value / 32767.0f;
         GLint i, j;
         GLfloat (*rgba)[4], (*dest)[4];

         rgba = malloc(width * 4 * sizeof(GLfloat));
         dest = malloc(width * 4 * sizeof(GLfloat));

         if (rgba && dest) {
            for (j = 0; j < height; j++) {
               GLshort *acc = (GLshort *) accMap;

               for (i = 0; i < width; i++) {
                  rgba[i][0] = acc[i * 4 + 0] * scale;
                  rgba[i][1] = acc[i * 4 + 1] * scale;
                  rgba[i][2] = acc[i * 4 + 2] * scale;
                  rgba[i][3] = acc[i * 4 + 3] * scale;
               }

               if (masking) {

                  /* get existing colors from dest buffer */
                  _mesa_unpack_rgba_row(accum_color_format(ctx, colorRb),
                                        width, colorMap, dest);

                  /* use the dest colors where mask[channel] = 0 */
                  if (!GET_COLORMASK_BIT(ctx->Color.ColorMask, buffer, 0)) {
                     for (i = 0; i < width; i++)
                        rgba[i][RCOMP] = dest[i][RCOMP];
                  }
                  if (!GET_COLORMASK_BIT(ctx->Color.ColorMask, buffer, 1)) {
                     for (i = 0; i < width; i++)
                        rgba[i][GCOMP] = dest[i][GCOMP];
                  }
                  if (!GET_COLORMASK_BIT(ctx->Color.ColorMask, buffer, 2)) {
                     for (i = 0; i < width; i++)
                        rgba[i][BCOMP] = dest[i][BCOMP];
                  }
                  if (!GET_COLORMASK_BIT(ctx->Color.ColorMask, buffer, 3)) {
                     for (i = 0; i < width; i++)
                        rgba[i][ACOMP] = dest[i][ACOMP];
                  }
               }

               _mesa_pack_float_rgba_row(accum_color_format(ctx, colorRb), width,
                                         (const GLfloat (*)[4]) rgba, colorMap);

               accMap += accRowStride;
               colorMap += colorRowStride;
            }
         }
         else {
            _mesa_error(ctx, GL_OUT_OF_MEMORY, "glAccum");
            success = GL_FALSE;
         }
         free(rgba);
         free(dest);
      }
      else {
         /* other types someday? */
         success = GL_FALSE;
      }

      _mesa_unmap_renderbuffer(ctx, colorRb);
   }

   _mesa_unmap_renderbuffer(ctx, accRb);
   return success;
}



/* Native operations leave an exact replay journal for software fallback. */
static void
accum(struct gl_context *ctx, GLenum op, GLfloat value)
{
   GLint xpos, ypos, width, height;
   GLboolean success = GL_FALSE;

   if (!ctx->DrawBuffer->Attachment[BUFFER_ACCUM].Renderbuffer) {
      _mesa_warning(ctx, "Calling glAccum() without an accumulation buffer");
      return;
   }

   if (!_mesa_check_conditional_render(ctx))
      return;

   _mesa_update_draw_buffer_bounds(ctx, ctx->DrawBuffer);

   xpos = ctx->DrawBuffer->_Xmin;
   ypos = ctx->DrawBuffer->_Ymin;
   width =  ctx->DrawBuffer->_Xmax - ctx->DrawBuffer->_Xmin;
   height = ctx->DrawBuffer->_Ymax - ctx->DrawBuffer->_Ymin;

   if (width && height &&
       !(op == GL_ADD && value == 0.0f) &&
       !(op == GL_MULT && value == 1.0f) &&
       !(op == GL_ACCUM && value == 0.0f)) {
      int native = accum_try_native(ctx, op, value, NULL,
                                    xpos, ypos, width, height);
      if (native != 0)
         return;
   }

   switch (op) {
   case GL_ADD:
      if (value != 0.0F) {
         success = accum_scale_or_bias(ctx, value, xpos, ypos,
                                       width, height, GL_TRUE);
      }
      break;
   case GL_MULT:
      if (value != 1.0F) {
         success = accum_scale_or_bias(ctx, value, xpos, ypos,
                                       width, height, GL_FALSE);
      }
      break;
   case GL_ACCUM:
      if (value != 0.0F) {
         success = accum_or_load(ctx, value, xpos, ypos,
                                 width, height, GL_FALSE);
      }
      break;
   case GL_LOAD:
      success = accum_or_load(ctx, value, xpos, ypos,
                              width, height, GL_TRUE);
      break;
   case GL_RETURN:
      success = accum_return(ctx, value, xpos, ypos, width, height);
      break;
   default:
      UNREACHABLE("invalid mode in _mesa_Accum()");
      break;
   }
   (void)success;
}


void
_mesa_init_accum( struct gl_context *ctx )
{
   /* Accumulate buffer group */
   ASSIGN_4V( ctx->Accum.ClearColor, 0.0, 0.0, 0.0, 0.0 );
}


void GLAPIENTRY
_mesa_Accum( GLenum op, GLfloat value )
{
   GET_CURRENT_CONTEXT(ctx);
   FLUSH_VERTICES(ctx, 0, 0);

   switch (op) {
   case GL_ADD:
   case GL_MULT:
   case GL_ACCUM:
   case GL_LOAD:
   case GL_RETURN:
      /* OK */
      break;
   default:
      _mesa_error(ctx, GL_INVALID_ENUM, "glAccum(op)");
      return;
   }

   if (ctx->DrawBuffer->Visual.accumRedBits == 0) {
      _mesa_error(ctx, GL_INVALID_OPERATION, "glAccum(no accum buffer)");
      return;
   }

   if (ctx->DrawBuffer != ctx->ReadBuffer) {
      /* See GLX_SGI_make_current_read or WGL_ARB_make_current_read,
       * or GL_EXT_framebuffer_blit.
       */
      _mesa_error(ctx, GL_INVALID_OPERATION,
                  "glAccum(different read/draw buffers)");
      return;
   }

   if (ctx->NewState)
      _mesa_update_state(ctx);

   if (ctx->DrawBuffer->_Status != GL_FRAMEBUFFER_COMPLETE_EXT) {
      _mesa_error(ctx, GL_INVALID_FRAMEBUFFER_OPERATION_EXT,
                  "glAccum(incomplete framebuffer)");
      return;
   }

   if (ctx->RasterDiscard)
      return;

   if (ctx->RenderMode == GL_RENDER) {
      accum(ctx, op, value);
   }
}
