#ifndef CAPU_STREAM_H
#define CAPU_STREAM_H

#include "capu_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t bytes[CAPU_REQUEST_SIZE];
    size_t used;
} capu_stream;

void capu_stream_reset(capu_stream *stream);

/*
 * Feed one byte. Emit at most one 36-byte response. The scanner keeps at most
 * 44 bytes and resynchronizes on the next valid CAPU frame after bad data.
 * The caller must provide response capacity >= CAPU_RESPONSE_SIZE.
 */
size_t capu_stream_feed(capu_stream *stream, capu_context *context,
                       uint8_t byte, uint8_t *output, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
