# CAPU command-validation firmware

This prototype validates and decodes one vessel command from the existing
EcoFairCHMARL action representation. It does not contain a trained neural
policy, command a motor, or establish a physical vessel safety guarantee.
Central policy execution remains on the host.

## Files

| Path | Role |
| --- | --- |
| `core/capu_core.h`, `core/capu_core.c` | Allocation-free C99 frame validator, session tracking, and command semantics. |
| `core/capu_stream.h`, `core/capu_stream.c` | Bounded scanner that recovers after malformed bytes or a failed checksum. |
| `native/main.c` | Runs the same core as a binary stdin/stdout process on Linux or macOS. |
| `esp32s3/` | Prepared ESP-IDF v5.4.2 wrapper for ESP32-S3-DevKitC-1-N8R8. |

## Native build

From the repository root:

```sh
sh capu/firmware/build_native.sh
```

The output is `capu/firmware/build/capu_native`. The script uses `CC` when set,
otherwise `cc`, and enables C99, `-Wall`, `-Wextra`, `-Werror`, and `-pedantic`.
An optional first argument changes the output path. The executable writes only
binary responses to stdout. Read/write errors are sent to stderr and return
exit status 2. A partial final input frame produces no response.

The native executable validates the C core and framing on the development
computer. Its timing is not an ESP32 timing measurement. Native execution is
not a test of USB hardware, flashing, board power consumption, or actuator
behavior.

## Frame and session behavior

The wire format uses explicit little-endian integer encoding. Requests are
44 bytes and responses are 36 bytes. CRC-32 is the IEEE reflected algorithm
used by Python `zlib.crc32`, covering every byte except the final four-byte
checksum. No C struct is copied to the wire.

The header is `CAPU`, version 1, message type, payload length, a nonzero
32-bit session identifier, and a 32-bit sequence number. Type 1 carries a
24-byte request; type 2 carries a 16-byte response.

A process or device boot starts unbound. The first request with a valid frame
and checksum must have sequence 1 and a nonzero session. It binds the session.
Later requests must use the same session and a strictly larger sequence;
gaps are accepted. Sequence numbers never wrap. Reaching `0xffffffff` requires
a new process or device reset before starting another session. Reopening the
serial port alone does not clear the device's session.

A frame that passes envelope checks consumes its sequence even when its
payload is rejected. Incorrect framing or CRC produces no response and does
not change the session. A zero session produces `BAD_REQUEST` without binding.
An incorrect first sequence produces `REPLAY` without binding. A different
session after binding produces `SESSION_MISMATCH` without replacing the
existing session.

| Result | Value | Meaning |
| --- | ---: | --- |
| `ACCEPT` | 0 | The represented command passed the declared checks. |
| `BAD_REQUEST` | 1 | A field is outside the supported range or the state is inconsistent. |
| `DESTINATION_DENIED` | 2 | The effective directive or active route is outside the allowed destination mask. |
| `SPEED_DENIED` | 3 | The proposed speed level is outside the allowed speed mask. |
| `REPLAY` | 4 | The sequence is invalid for the current session. |
| `SESSION_MISMATCH` | 5 | The device is already bound to another session. |

Every rejection returns speed index 255, directives/destination -1, and
accepted code 65535. These are transport sentinels. The host must not pass them
to the maritime environment's numeric action decoder.

**Action code zero is a valid command: destination zero at speed factor 0.5.**
It is never used to represent a rejection, stop, or emergency action. The
source model does not provide a general stop action.

The request's high-level update interval controls when a destination proposal
can replace the previous directive. An in-flight vessel retains its active
route destination. Both its effective directive and effective destination
must be permitted. The firmware does not change the source model's queuing,
occupancy, fuel calculation, or fairness reward.

The CRC detects transmission corruption; it is not sender authentication.
Masks and state are supplied by the host. Session/sequence checks reject
replay within one boot but do not establish trusted observations or global
authorization. The host owns observation freshness and the end-to-end response
deadline. This core has no shared clock, and accepts no timing claim from
another clock domain.

## Prepared ESP32-S3 build

Use the **ESP32-S3-WROOM-1-N8R8** module variant: 8 MB flash and 8 MB Octal
PSRAM. The non-PSRAM N8 board is a different configuration. The checked-in
configuration requires the detected flash and PSRAM sizes to be 8 MB each.
Initialization mismatch stops the application until reset. The core itself
does not require PSRAM; its configuration makes the intended module explicit
for later policy experiments.

With an installed, activated **ESP-IDF v5.4.2** toolchain:

```sh
cd capu/firmware/esp32s3
idf.py set-target esp32s3
idf.py build
```

The CMake project rejects a different target or SDK version. The SDK and
Xtensa cross compiler are not bundled. A successful native build does not
establish that this wrapper has been cross-compiled. Record the successful
SDK commit, build output, binary hash, and board identity when completing
that separate qualification.

The application uses the native USB Serial/JTAG driver for binary CAPU frames.
UART0 is the primary console and the secondary USB console is disabled.
Startup memory diagnostics and error text use UART0. Do not change the
console to USB Serial/JTAG or run a text terminal on the CAPU channel. ROM
startup bytes may still be present around reset, so the host must synchronize
to valid CAPU frames before accepting responses.

The first lab setup needs only the development board and USB connection. No
motor, rudder, relay, or external actuator pins are configured. The USB
peripheral uses its own dedicated pins. The wrapper does not initialize
Wi-Fi or Bluetooth, and it does not reconnect or restart a session on its own.
A failed/incomplete USB write stops the task until a reset. The host must
treat the missing or late response as no command.

The ESP-IDF USB driver and RTOS allocate memory; only the portable validator
and scanner are allocation-free. The scanner stores at most one 44-byte
request. Runtime heap/stack usage and power still require board measurements.

## Primary implementation references

These references informed the prepared wrapper, not a hardware-test claim:

- [ESP-IDF v5.4.2 USB Serial/JTAG driver header](https://github.com/espressif/esp-idf/blob/v5.4.2/components/esp_driver_usb_serial_jtag/include/driver/usb_serial_jtag.h).
- [ESP-IDF v5.4.2 USB driver component](https://github.com/espressif/esp-idf/blob/v5.4.2/components/esp_driver_usb_serial_jtag/CMakeLists.txt).
- [ESP-IDF v5.4.2 PSRAM API](https://github.com/espressif/esp-idf/blob/v5.4.2/components/esp_psram/include/esp_psram.h).
- [ESP-IDF v5.4.2 configuration reference](https://docs.espressif.com/projects/esp-idf/en/v5.4.2/esp32s3/api-reference/kconfig.html), particularly primary/secondary console and Octal PSRAM settings.
