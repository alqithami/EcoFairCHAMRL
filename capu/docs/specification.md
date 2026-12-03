# CAPU v0 prototype specification

Version 0.1.0 - 3 December 2026

## 1. Objective and first release

Build a reproducible connection between the existing EcoFairCHMARL command
representation and an embedded endpoint. The first release implements command
validation and decoding for one selected vessel. It preserves the existing
source semantics and separates an absent command from valid numeric commands.
It provides a portable C core, host adapter, bounded protocol, native process
verification, and an ESP32-S3 USB wrapper.

The longer-term CAPU objective is onboard local policy execution, constrained
action selection, local accounting and hierarchical coordination. That stage
requires an identified policy artifact and validated observation/action
contract. It is not claimed by the first release.

## 2. Verified source basis

Source: `alqithami/EcoFairCHAMRL`, commit
`ca2856d5e20fc324eae9972293a6a8bf22a8ddc1`.
The complete inspected tree contains `EcoFairCHMARL.py` and `README.md`.
There is no saved policy checkpoint or existing embedded implementation.

The code uses a single SB3 PPO policy over the fleet. Its observation has
8*N+2 float32 values and its Box action has N scalar components. The model
structure is not a separately trained policy per vessel. See the
[source audit](../../docs/source-audit.md) for exact code evidence.

Per-vessel observation order: status, current port (-1 traveling), high-level
directive, selected speed factor, cumulative model fuel, queue time, remaining
distance, recorded current speed. Two trailing globals are `global_emissions`
and steps remaining. The source adds raw simulated fuel to `global_emissions`;
no physical CO2 conversion is present. The recorded speed remains the departure
value during later travel. These meanings are preserved and labeled.

Each action is rounded with Python's ties-to-even rule and clamped to
0..3*P-1. Destination is code//3; speed index is code%3, selecting 0.5, 0.75 or
1.0 times the vessel's maximum speed. Code zero is valid and can initiate
travel. Destination updates occur only at the hierarchy interval, default 5
steps. An active voyage retains its committed destination. The actual active
destination is absent from the flat observation and must be provided from
environment state.

## 3. Partition of responsibilities

| Component | First-release responsibility |
| --- | --- |
| Host simulator | Own fleet state, source dynamics, observation capture and step application |
| Host policy | Supply an identified joint action; current verification uses explicitly scripted fixture actions |
| Python adapter | Preserve source rounding, state representation and hierarchy semantics |
| Host transaction manager | Bind the action to its observation snapshot, session, sequence, response and expiry |
| C endpoint | Validate integer fields, session/sequence, destination permissions and speed permissions; return a decision |
| ESP32 wrapper | Carry the same C endpoint over native USB and check the selected module's memory configuration |
| Higher-level coordinator | Own global coordination, policy updates and authorization masks |

Global fairness/emission penalties in the source are not hard guarantees.
The endpoint enforces only the explicit masks and structural constraints
represented in its request. No physical sensor interpretation or actuation is
implemented. Connecting these numerical simulator commands directly to a ship
motor would change their meaning and is outside this specification.

## 4. Interface and engineering targets

| Requirement | First prototype decision | Evidence/qualification |
| --- | --- | --- |
| Host link | Wired native USB CDC-ACM; binary frames | Wrapper prepared; board test required |
| Frame size | 44-byte request, 36-byte response | Implemented and tested in C/Python |
| Concurrent requests | One outstanding per client | Implemented |
| Supported port IDs | Up to 32 per configured experiment | Bounds and masks tested |
| Observation-to-application budget | Initial target 100 ms | Host-enforced, configurable; not a field-derived deadline |
| Request/response budget | Initial target 100 ms | Host-enforced; earlier observation expiry takes precedence |
| Numerical action conversion | Host Python ties-to-even, then source clamp | Boundary and parity tests |
| Firmware allocation | No allocation in C core/scanner | SDK and RTOS allocate separately |
| Power input | USB-powered development board, nominal 5 V input | Physical draw/energy remains unmeasured |
| Memory selection | N8R8 variant: 8 MB flash, 8 MB Octal PSRAM | Datasheet capacity and runtime startup check, not model-fit evidence |
| Physical outputs | None | No motor/relay/PWM control in this release |

The [protocol specification](protocol.md) defines every field and failure
transition. A rejection leaves the simulator unadvanced. This is a simulator
control decision; the legacy model has no general physical stop command.

## 5. Hardware decision and PCB boundary

Use **ESP32-S3-DevKitC-1-N8R8** as the provisional first target. Its exact
WROOM-1-N8R8 module provides 8 MB flash and 8 MB PSRAM, giving room for later
policy experiments. It is not a minimum requirement for the current small
validator, nor a claim that the eventual policy fits. Pico 2 remains an
alternative if the measured working set fits its SRAM. Detailed manufacturer
sources and pin/power considerations are in [hardware notes](hardware.md).

For the first lab run, connect only the board and a suitable USB data cable.
Use native USB for binary traffic and UART0 for diagnostics. Build with pinned
ESP-IDF v5.4.2. Verify the module marking and startup memory record. The code
checks for 8 MB flash and 8 MB initialized PSRAM before processing commands.

A custom carrier PCB is the subsequent manufacturing deliverable. Before
layout, freeze the processor/module, power arrangement, connector functions,
voltage levels, test points and mounting envelope from measured requirements.
PCB production files are not included in this release because these decisions
have not yet been established by a board experiment.

## 6. Validation and limits

The native verification strictly compiles the C code and runs the Python unit
suite, including 512 generated semantic cases. It tests source rounding,
hierarchy boundaries, active routes, malformed frames, checksums, replay,
session changes, zero permissions, explicit no-command behavior, stale or
future observations, expiry boundaries and environment changes while waiting.

The integration probe checks the original source hash, extracts only the
reviewed step/observation and fairness functions, and runs them in a
deterministic two-vessel, three-port fixture. Every one of 60 guarded steps is
compared with direct source-method execution. Full observations, rewards,
termination flags and info are compared. Commands are scripted protocol
fixtures; no learned or optimal policy result is asserted. This does not
validate the source simulator's physics, queuing rules or scientific claims.

Native timings describe process communication on the host. They are not
ESP32 inference measurements, real-time worst-case guarantees, or energy
measurements. The separate CI firmware build validates compiler/SDK
compatibility; only an actual device experiment can validate boot, USB,
on-board timing and power. Current source issues are documented rather than
silently changed in an interface experiment.

## 7. Acceptance gates and next work

1. **Source/interface gate:** preserve the inspected source, pass native
   verification, and record exact code hashes and replay evidence.
2. **Firmware build gate:** compile the wrapper with pinned SDK/target,
   preserve the binary hashes and compiler/build evidence.
3. **USB bench gate:** record board/module revision, flashed binary hash,
   detected memory, host setup and transport. Replay fixed cases, disconnect,
   reset, malformed traffic and deadlines. Record timing distributions and
   the largest observed latency, not a worst-case proof.
4. **Policy gate:** obtain or train and save a clearly identified policy;
   include configuration, source version, seed, preprocessing, action decoding,
   checkpoint hash and evaluation data. A local policy needs its own training
   or justified transformation; slicing eight features out of the joint policy
   does not create one. Correct the source-model issues relevant to that study
   before drawing performance conclusions.
5. **Embedded inference gate:** export the selected computation, measure total
   memory and numerical/action agreement, and evaluate quantization changes at
   decision boundaries. Keep global state and coordination explicitly scoped.
6. **PCB gate:** measure board power at the stated supply boundary, define
   external signals and mechanical fit, then prepare schematic, PCB layout,
   BOM, Gerbers/drill files, placement file and functional test instructions.

No purchase, PCB order, silicon fabrication, physical actuation, or deployment
is implied by successful completion of the source/interface gate.

## Sources

- [Inspected EcoFair source](https://github.com/alqithami/EcoFairCHAMRL/blob/ca2856d5e20fc324eae9972293a6a8bf22a8ddc1/EcoFairCHMARL.py)
- [Espressif DevKitC-1 v1.1 guide](https://documentation.espressif.com/api/resource/path/docs/projects/esp-dev-kits/en/latest/esp32s3/esp32-s3-devkitc-1/user_guide.html)
- [ESP-IDF USB Serial/JTAG documentation](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/usb-serial-jtag-console.html)
- [ESP-IDF v5.4.2 automated-build container](https://docs.espressif.com/projects/esp-idf/en/v5.4.2/esp32s3/api-guides/tools/idf-docker-image.html)
- [Raspberry Pi Pico 2 specifications](https://www.raspberrypi.com/products/raspberry-pi-pico-2/)
- [JLCPCB assembly input requirements](https://jlcpcb.com/help/article/pcb-assembly-faqs)
