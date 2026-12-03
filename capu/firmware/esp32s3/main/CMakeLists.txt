idf_component_register(
    SRCS "main.c" "../../core/capu_core.c" "../../core/capu_stream.c"
    INCLUDE_DIRS "../../core"
    REQUIRES esp_driver_usb_serial_jtag esp_psram spi_flash heap
)
target_compile_options(${COMPONENT_LIB} PRIVATE -Wall -Wextra -Werror)
