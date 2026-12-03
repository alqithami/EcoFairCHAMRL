#include "capu_core.h"

#include <string.h>

static const uint8_t magic[4] = {'C', 'A', 'P', 'U'};

static uint16_t read_u16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static int16_t read_i16(const uint8_t *p)
{
    uint16_t value = read_u16(p);
    return (int16_t)(value <= 32767u ? (int32_t)value : (int32_t)value - 65536);
}

static uint32_t read_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void write_u16(uint8_t *p, uint16_t value)
{
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8);
}

static void write_u32(uint8_t *p, uint32_t value)
{
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8);
    p[2] = (uint8_t)(value >> 16);
    p[3] = (uint8_t)(value >> 24);
}

void capu_context_reset(capu_context *context)
{
    if (context != NULL) {
        context->session = 0;
        context->last_sequence = 0;
    }
}

uint32_t capu_crc32(const uint8_t *data, size_t length)
{
    uint32_t crc = UINT32_C(0xffffffff);
    size_t i;
    unsigned bit;

    for (i = 0; i < length; ++i) {
        crc ^= data[i];
        for (bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ ((crc & 1u) ? UINT32_C(0xedb88320) : 0u);
        }
    }
    return crc ^ UINT32_C(0xffffffff);
}

static int valid_port(int16_t port, uint16_t count)
{
    return port >= 0 && (uint16_t)port < count;
}

static capu_result check_payload(const uint8_t *p, uint8_t *speed,
                                int16_t *directive, int16_t *destination,
                                uint16_t *accepted_code)
{
    uint16_t ports = read_u16(p + 2);
    uint32_t step = read_u32(p + 4);
    uint16_t interval = read_u16(p + 8);
    uint8_t status = p[10];
    uint8_t speed_mask = p[11];
    int16_t current = read_i16(p + 12);
    int16_t previous = read_i16(p + 14);
    int16_t active = read_i16(p + 16);
    uint16_t code = read_u16(p + 18);
    uint32_t destinations = read_u32(p + 20);
    uint32_t port_bits;
    uint8_t candidate_speed;
    int16_t candidate_directive;
    int16_t candidate_destination;

    if (ports == 0u || ports > 32u || interval == 0u || status > 2u
        || (speed_mask & (uint8_t)~7u) != 0u
        || code >= (uint16_t)(3u * ports) || !valid_port(previous, ports)) {
        return CAPU_BAD_REQUEST;
    }
    port_bits = ports == 32u ? UINT32_MAX : (UINT32_C(1) << ports) - 1u;
    if ((destinations & ~port_bits) != 0u) {
        return CAPU_BAD_REQUEST;
    }
    if (status == 2u) {
        if (current != -1 || !valid_port(active, ports)) {
            return CAPU_BAD_REQUEST;
        }
    } else if (!valid_port(current, ports) || active != -1) {
        return CAPU_BAD_REQUEST;
    }

    candidate_speed = (uint8_t)(code % 3u);
    candidate_directive = step % interval == 0u ? (int16_t)(code / 3u) : previous;
    candidate_destination = status == 2u ? active : candidate_directive;
    if ((destinations & (UINT32_C(1) << (uint16_t)candidate_directive)) == 0u
        || (destinations & (UINT32_C(1) << (uint16_t)candidate_destination)) == 0u) {
        return CAPU_DESTINATION_DENIED;
    }
    if ((speed_mask & (uint8_t)(1u << candidate_speed)) == 0u) {
        return CAPU_SPEED_DENIED;
    }
    *speed = candidate_speed;
    *directive = candidate_directive;
    *destination = candidate_destination;
    *accepted_code = code;
    return CAPU_ACCEPT;
}

size_t capu_process_frame(capu_context *context,
                          const uint8_t *input, size_t length,
                          uint8_t *output, size_t capacity)
{
    uint32_t session;
    uint32_t sequence;
    uint16_t vessel;
    uint32_t step;
    uint8_t speed = UINT8_MAX;
    int16_t directive = -1;
    int16_t destination = -1;
    uint16_t accepted_code = UINT16_MAX;
    capu_result result;

    if (context == NULL || input == NULL || output == NULL
        || length != CAPU_REQUEST_SIZE || capacity < CAPU_RESPONSE_SIZE) {
        return 0;
    }
    if (memcmp(input, magic, sizeof(magic)) != 0
        || input[4] != CAPU_PROTOCOL_VERSION || input[5] != 1u
        || read_u16(input + 6) != CAPU_REQUEST_PAYLOAD_SIZE
        || read_u32(input + 40) != capu_crc32(input, 40)) {
        return 0;
    }

    session = read_u32(input + 8);
    sequence = read_u32(input + 12);
    vessel = read_u16(input + 16);
    step = read_u32(input + 20);
    if (session == 0u) {
        result = CAPU_BAD_REQUEST;
    } else if (context->session != 0u && session != context->session) {
        result = CAPU_SESSION_MISMATCH;
    } else if ((context->session == 0u && sequence != 1u)
               || (context->session != 0u && sequence <= context->last_sequence)) {
        result = CAPU_REPLAY;
    } else {
        /* A well-framed request consumes its sequence even when denied. */
        context->session = session;
        context->last_sequence = sequence;
        result = check_payload(input + CAPU_HEADER_SIZE, &speed, &directive,
                               &destination, &accepted_code);
    }

    memcpy(output, magic, sizeof(magic));
    output[4] = CAPU_PROTOCOL_VERSION;
    output[5] = 2u;
    write_u16(output + 6, CAPU_RESPONSE_PAYLOAD_SIZE);
    write_u32(output + 8, session);
    write_u32(output + 12, sequence);
    write_u16(output + 16, vessel);
    output[18] = (uint8_t)result;
    output[19] = speed;
    write_u16(output + 20, (uint16_t)directive);
    write_u16(output + 22, (uint16_t)destination);
    write_u16(output + 24, accepted_code);
    write_u16(output + 26, 0u);
    write_u32(output + 28, step);
    write_u32(output + 32, capu_crc32(output, 32));
    return CAPU_RESPONSE_SIZE;
}
