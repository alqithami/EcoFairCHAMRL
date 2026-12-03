#include "capu_stream.h"

#include <string.h>

static const uint8_t magic[4] = {'C', 'A', 'P', 'U'};

void capu_stream_reset(capu_stream *stream)
{
    if (stream != NULL) {
        stream->used = 0;
    }
}

static void discard_first(capu_stream *stream)
{
    --stream->used;
    memmove(stream->bytes, stream->bytes + 1, stream->used);
}

size_t capu_stream_feed(capu_stream *stream, capu_context *context,
                       uint8_t byte, uint8_t *output, size_t capacity)
{
    size_t response;

    if (stream == NULL || context == NULL || output == NULL
        || capacity < CAPU_RESPONSE_SIZE || stream->used >= CAPU_REQUEST_SIZE) {
        return 0;
    }
    stream->bytes[stream->used++] = byte;
    for (;;) {
        if (stream->used < sizeof(magic)) {
            return 0;
        }
        if (memcmp(stream->bytes, magic, sizeof(magic)) != 0) {
            discard_first(stream);
            continue;
        }
        if (stream->used < CAPU_HEADER_SIZE) {
            return 0;
        }
        if (stream->bytes[4] != CAPU_PROTOCOL_VERSION || stream->bytes[5] != 1u
            || stream->bytes[6] != CAPU_REQUEST_PAYLOAD_SIZE
            || stream->bytes[7] != 0u) {
            discard_first(stream);
            continue;
        }
        if (stream->used < CAPU_REQUEST_SIZE) {
            return 0;
        }
        response = capu_process_frame(context, stream->bytes, stream->used,
                                      output, capacity);
        if (response != 0u) {
            stream->used = 0;
            return response;
        }
        /* Failed CRC: retain a possible frame prefix inside the bad frame. */
        discard_first(stream);
    }
}
