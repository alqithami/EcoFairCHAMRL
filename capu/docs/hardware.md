# CAPU hardware selection and qualification

Research date: 2026-12-03. The board choice is provisional and is not a procurement decision. This document describes the prepared firmware target and the evidence needed from a physical board.

## Current implementation

The first CAPU device is a **command validator and decoder**. The host supplies a proposed EcoFairCHMARL vessel command, the relevant state, and destination/speed masks. The portable C core checks the frame, session, sequence, and command semantics, then returns an acceptance or rejection result. The ESP32 wrapper carries those requests and responses over native USB.

Policy execution belongs on the host in this stage. The inspected source has no saved trained policy checkpoint, and this firmware does not implement neural inference. Its demonstration commands establish protocol and decoding behavior. They do not establish learned-policy performance.

The firmware has no physical actuator outputs. A successful validation means that the represented command passed the implemented checks using host-supplied information. It does not establish collision avoidance, trusted observations, or a physical vessel safety guarantee. The host handles observation freshness and its response deadline; the device core has no shared clock or deadline enforcement. See [the firmware documentation](../firmware/README.md) for the exact session, rejection, and action-code behavior.

## Prepared target

**ESP32-S3-DevKitC-1-N8R8**, containing **ESP32-S3-WROOM-1-N8R8**, is the prepared development-board target. The exact suffix distinguishes it from boards with different memory. Its additional memory allows later policy experiments to be considered without committing to a custom PCB. The present validator does not need that PSRAM capacity. [E1]

The wrapper is pinned to **ESP-IDF v5.4.2** and the `esp32s3` target. The project rejects another SDK version or target. Its checked-in settings select 8 MB flash, Octal PSRAM, UART0 text logging, and no secondary USB console.

At startup, the wrapper requires initialized PSRAM and detected flash and PSRAM sizes of **8,388,608 bytes each**. A mismatch stops the application until reset. It logs the detected sizes and available internal heap through UART0. Those checks qualify the intended memory configuration; they do not measure a future policy's memory needs or execution time.

## Candidate comparison

The Pico 2 is a possible later alternative, not a second implemented firmware target.

| Property | ESP32-S3-DevKitC-1-N8R8 | Raspberry Pi Pico 2, non-W |
|---|---|---|
| CPU | Dual Xtensa LX7, up to 240 MHz [E2] | Dual Cortex-M33 or dual Hazard3 RISC-V, 150 MHz [P1] |
| Internal SRAM | 512 KB, plus 16 KB RTC SRAM [E2] | 520 KB [P1] |
| Additional RAM | 8 MB Octal PSRAM for this module [E1] | No external PSRAM fitted on the standard board [P2] |
| Flash | 8 MB Quad SPI for this module [E1] | 4 MB on-board QSPI [P1] |
| Wired host interface | Native USB Serial/JTAG; separate USB-to-UART bridge [E1, E3] | USB device interface; UF2 loading; SWD debug connection [P2] |
| Relevant interfaces | UART, SPI, I2C and GPIO; Wi-Fi/BLE available [E2] | UART, SPI, I2C, PWM and programmable I/O; no radio on non-W board [P1] |
| Carrier integration path | Selected WROOM module and its documented footprint [E6, E7] | Castellated module with documented footprint [P2] |
| Implementation status here | Prepared ESP-IDF wrapper around the portable C core | Comparison only; no Pico wrapper supplied |

Usable application memory is lower than total SRAM. ESP-IDF also imposes allocation and cache restrictions on external RAM, so PSRAM and internal SRAM must be measured separately. [E4] CPU clock and memory capacity alone do not establish latency or energy performance.

## Lab equipment

| Item | Purpose |
|---|---|
| One board with the exact N8R8 module identity | Prepared firmware target; record the board revision and module marking. |
| USB data cable suitable for the Mac and board connector | Power, flashing, and native USB command exchange. Use a second data cable when collecting UART0 diagnostics concurrently. |
| Optional USB power meter with documented accuracy and sampling behavior | Measure board-level supply power. The meter must preserve the data connection when placed in the CAPU USB path. |

The cited official board guide uses Micro-USB. Confirm the physical connector before choosing a cable; a USB-C Mac needs a matching cable or adapter. [E1] No motor, rudder, relay, sensor, or breadboard wiring is needed for this stage.

## USB and power arrangement

The native ESP32-S3 USB connector carries **binary CAPU frames only**. UART0 diagnostics are available through the board's separate USB-to-UART connector. Keep text terminals and firmware log output off the binary endpoint. ROM startup bytes may be present around reset; the host must synchronize to a valid response frame before using it.

The selected code directly uses the USB Serial/JTAG driver. Do not apply the reference console configuration that redirects standard output to that USB endpoint: this project deliberately keeps the console on UART0. Native USB uses GPIO19/20. [E3]

Power the initial setup through USB. The manufacturer documents 5 V/GND and regulated 3.3 V/GND as alternative supply arrangements; use the board guide before adding external power. GPIO operates in a 3.3 V domain. GPIO35-37 are occupied by the selected Octal-memory configuration. [E1, E2]

If both USB connectors are attached during a power experiment, identify every supply path. A meter on one cable alone may miss current supplied by the other. State whether measurements cover the full development board, including the regulator, bridge, and LEDs. A meter suitable for average power may be too slow to resolve individual short command exchanges.

For any future Pico 2 port, the board's VSYS range is 1.8-5.5 V while its I/O supply is fixed at 3.3 V; ADC-capable pins have additional input limits. Its input-supply range is not an external-signal specification. [P2]

## Building on the Mac

Use the **v5.4.2** Linux/macOS setup instructions [E5] and activate that SDK environment. The prepared project uses the v5.4.2 installation flow; newer ESP-IDF installation instructions are not the project version requirement.

From the repository root, after installing and activating the pinned toolchain:

```sh
cd capu/firmware/esp32s3
idf.py set-target esp32s3
idf.py build
```

The toolchain and board are separate from the repository. Record a successful cross-build, SDK commit, compiler version, firmware hash, flash operation, and physical board identity during qualification. Native host execution of the shared C core does not establish any of those hardware results.

The exact commands for the native C build and the ESP32 wrapper are maintained in [the firmware README](../firmware/README.md).

## Physical-board acceptance record

Complete this checklist with observations and attached logs. It contains measurement requirements, not promised performance figures.

- [ ] Record the module marking, board revision, SDK/compiler versions, source revision, and firmware hash.
- [ ] Cross-compile with the pinned SDK and confirm flashing and reset behavior on the identified board.
- [ ] Capture UART0 startup diagnostics showing the expected flash/PSRAM sizes and available internal heap.
- [ ] Identify both serial endpoints and confirm that CAPU responses are decoded from the native USB channel without application text mixed into it.
- [ ] Replay known accepted and rejected commands and compare the device's results with the host/native reference, including route persistence and high-level update behavior.
- [ ] Exercise malformed, fragmented and corrupted frames, invalid fields, replayed sequences, session changes, disconnects, and resets. Record recovery and required resets. Treat a missing or late response as no command.
- [ ] Verify that rejection sentinels never reach the maritime action decoder. Action code zero is a valid source-model command, not a stop or rejection marker.
- [ ] Measure host-observed round-trip latency under a recorded workload, including its distribution and largest observed value. Label native-host timing separately. Additional instrumentation is needed to separate device parsing, checking, and USB service time.
- [ ] Record runtime heap and task-stack use, with instrumentation where needed. Startup free-heap output alone does not establish peak usage.
- [ ] If measuring power, record the meter, supply boundary, all connected power paths, voltage, sampling method, workload, and duration. Report average board power or measured energy with their limits; do not infer per-command chip energy from a slow meter.
- [ ] Confirm that the tested firmware configures no physical actuator output and that the host retains freshness/deadline responsibility.

A maximum observed latency is not a proven worst-case execution-time bound. Hardware acceptance establishes only the behavior exercised and recorded by these tests.

## Learned policy and carrier PCB stages

Before adding inference, obtain a real checkpoint with documented training provenance, observation normalization/order, action encoding, and any recurrent state. Determine its operator support, numeric representation, weight storage, and peak working set. Compare a portable implementation against the original policy before evaluating quantization on the board.

Then measure inference and end-to-end latency, memory, action agreement, constraint outcomes, and energy on representative traces. Those measurements determine whether N8R8 remains suitable, whether a smaller board is sufficient, or whether dedicated hardware merits investigation. No current demonstration result supplies that evidence.

Freeze a carrier design after the board experiment establishes the required connectors, power arrangement, signal levels, measurement access, and physical dimensions. Use the **module datasheet and hardware design guidelines** for footprint, antenna placement, power, and USB routing [E6, E7]. The external-RAM software guide [E4] supports allocation decisions; it is not a carrier layout reference.

## Primary sources

- [E1] Espressif, [ESP32-S3-DevKitC-1 v1.1 User Guide](https://documentation.espressif.com/api/resource/path/docs/projects/esp-dev-kits/en/latest/esp32s3/esp32-s3-devkitc-1/user_guide.html).
- [E2] Espressif, [ESP32-S3 Series Datasheet](https://documentation.espressif.com/esp32-s3_datasheet_en.pdf).
- [E3] Espressif, [USB Serial/JTAG Controller Console, ESP-IDF v5.4.2](https://docs.espressif.com/projects/esp-idf/en/v5.4.2/esp32s3/api-guides/usb-serial-jtag-console.html). The project uses the driver directly and keeps this interface separate from the text console.
- [E4] Espressif, [Support for External RAM, ESP-IDF v5.4.2](https://docs.espressif.com/projects/esp-idf/en/v5.4.2/esp32s3/api-guides/external-ram.html).
- [E5] Espressif, [Standard Toolchain Setup for Linux and macOS, ESP-IDF v5.4.2](https://docs.espressif.com/projects/esp-idf/en/v5.4.2/esp32s3/get-started/linux-macos-setup.html).
- [E6] Espressif, [ESP32-S3-WROOM-1 and ESP32-S3-WROOM-1U Datasheet](https://documentation.espressif.com/esp32-s3-wroom-1_wroom-1u_datasheet_en.pdf).
- [E7] Espressif, [ESP32-S3 PCB Layout Design Guidelines](https://docs.espressif.com/projects/esp-hardware-design-guidelines/en/latest/esp32s3/pcb-layout-design.html), especially module positioning and USB layout.
- [P1] Raspberry Pi, [Pico 2 Product Specification](https://www.raspberrypi.com/products/raspberry-pi-pico-2/).
- [P2] Raspberry Pi, [Pico 2 Datasheet](https://datasheets.raspberrypi.com/pico/pico-2-datasheet.pdf).
