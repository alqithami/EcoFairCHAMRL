#ifndef CAPU_CORE_H
#define CAPU_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CAPU_PROTOCOL_VERSION 1u
#define CAPU_HEADER_SIZE 16u
#define CAPU_REQUEST_PAYLOAD_SIZE 24u
#define CAPU_RESPONSE_PAYLOAD_SIZE 16u
#define CAPU_REQUEST_SIZE 44u
#define CAPU_RESPONSE_SIZE 36u

typedef enum {
    CAPU_ACCEPT = 0,
    CAPU_BAD_REQUEST = 1,
    CAPU_DESTINATION_DENIED = 2,
    CAPU_SPEED_DENIED = 3,
    CAPU_REPLAY = 4,
    CAPU_SESSION_MISMATCH = 5
} capu_result;

/* session == 0 denotes an unbound device. Reset only at boot/new process. */
typedef struct {
    uint32_t session;
    uint32_t last_sequence;
} capu_context;

void capu_context_reset(capu_context *context);
uint32_t capu_crc32(const uint8_t *data, size_t length);

/*
 * Validate one complete request and write its response. Return 36 on a valid
 * envelope (including semantic rejection), otherwise 0. Bad framing/CRC and
 * insufficient output capacity do not mutate context. There is no actuation,
 * inference, timer, synchronization, or deadline enforcement in this core.
 */
size_t capu_process_frame(capu_context *context,
                          const uint8_t *input, size_t length,
                          uint8_t *output, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
