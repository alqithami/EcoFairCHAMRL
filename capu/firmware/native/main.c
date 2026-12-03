#include "capu_core.h"
#include "capu_stream.h"

#include <stdio.h>

int main(void)
{
    capu_context context;
    capu_stream stream;
    uint8_t response[CAPU_RESPONSE_SIZE];
    int value;

    capu_context_reset(&context);
    capu_stream_reset(&stream);
    while ((value = getchar()) != EOF) {
        size_t length = capu_stream_feed(&stream, &context, (uint8_t)value,
                                        response, sizeof(response));
        if (length != 0u) {
            if (fwrite(response, 1, length, stdout) != length || fflush(stdout) != 0) {
                fputs("CAPU native response write failed\n", stderr);
                return 2;
            }
        }
    }
    if (ferror(stdin)) {
        fputs("CAPU native request read failed\n", stderr);
        return 2;
    }
    return 0;
}
