#include "capu_core.h"
#include "capu_stream.h"

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>

#include "driver/usb_serial_jtag.h"
#include "esp_err.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_psram.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"

/* Text diagnostics use UART0. The native USB channel carries CAPU frames only. */
#if !CONFIG_ESP_CONSOLE_UART_DEFAULT || !CONFIG_ESP_CONSOLE_SECONDARY_NONE
#error "Keep logs on UART0 and disable the secondary USB console."
#endif

static const char *const tag = "capu";

static void halt_until_reset(void)
{
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

void app_main(void)
{
    capu_context context;
    capu_stream stream;
    uint8_t incoming[64];
    uint8_t response[CAPU_RESPONSE_SIZE];
    uint32_t flash_bytes = 0;
    size_t psram_bytes = esp_psram_get_size();
    usb_serial_jtag_driver_config_t config = {
        .tx_buffer_size = 256,
        .rx_buffer_size = 256
    };

    if (esp_flash_get_size(NULL, &flash_bytes) != ESP_OK
        || flash_bytes != UINT32_C(8388608)
        || !esp_psram_is_initialized() || psram_bytes != 8388608u) {
        ESP_LOGE(tag, "N8R8 memory qualification failed; reset required.");
        halt_until_reset();
    }
    ESP_LOGI(tag, "flash_bytes=%" PRIu32 " psram_bytes=%u free_internal_bytes=%u",
             flash_bytes, (unsigned)psram_bytes,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    ESP_LOGI(tag, "Command validation only. No motor or actuator outputs.");

    capu_context_reset(&context);
    capu_stream_reset(&stream);
    if (usb_serial_jtag_driver_install(&config) != ESP_OK) {
        ESP_LOGE(tag, "USB Serial/JTAG installation failed; reset required.");
        halt_until_reset();
    }

    for (;;) {
        int count = usb_serial_jtag_read_bytes(incoming, sizeof(incoming),
                                               pdMS_TO_TICKS(20));
        int i;
        if (count < 0) {
            ESP_LOGE(tag, "USB receive failed; reset required.");
            halt_until_reset();
        }
        for (i = 0; i < count; ++i) {
            size_t size = capu_stream_feed(&stream, &context, incoming[i],
                                           response, sizeof(response));
            if (size != 0u) {
                int written = usb_serial_jtag_write_bytes(response, size,
                                                          pdMS_TO_TICKS(100));
                if (written != (int)size
                    || usb_serial_jtag_wait_tx_done(pdMS_TO_TICKS(100)) != ESP_OK) {
                    ESP_LOGE(tag, "USB transmit incomplete; reset required.");
                    halt_until_reset();
                }
            }
        }
    }
}
