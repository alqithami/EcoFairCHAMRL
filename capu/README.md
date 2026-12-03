# CAPU prototype: source interface and command validation

CAPU v0 connects the existing EcoFairCHMARL action representation to a portable
C validator through a bounded binary protocol. The same C core runs as a native
process and has an ESP32-S3 USB firmware wrapper. It validates a host-proposed
command for one vessel; it does not yet execute a learned policy on the device.

The baseline repository has a joint fleet policy implementation but no saved
checkpoint. [Source audit](../docs/source-audit.md) records the exact inspected
commit, observation/action contract, and limitations. The original environment
source is retained byte for byte.

## Reproduce the verified native prototype

Use Python 3.12 and a C99 compiler (`cc`, GCC, or Apple Clang). From the repository
root, in your normal Python virtual environment:

```sh
python -m pip install -r capu/requirements-probe.txt
python -m capu.verify --output-dir capu-artifacts
```

This runs the required unit checks, strictly compiles the native C endpoint,
and executes a 60-step deterministic source-method fixture through a separate
process. It writes tests, a complete replay trace, and a validation receipt.
NumPy is needed only for the source-method probe; adapter and transport use the
Python standard library. Gym, Torch, and training are not invoked.

The fixture uses scripted commands and the exact reviewed `step` and `_get_obs`
functions. It compares every resulting observation, reward, termination flag,
and info value with direct source-method execution. This establishes interface
parity for that workload, not policy quality, a complete Gym training run, or
physical hardware performance.

## Integrate an actual host policy later

Capture an observation **before** computing the action. Pass that immutable
snapshot through the transaction so inference time counts toward freshness:

```python
from capu.host import capture_observation, apply_guarded_step

observation = capture_observation(env)
# Obtain joint_actions from the selected, identified host policy using
# observation.signature[0] with the original source's float32 convention.
result, exchange = apply_guarded_step(
    env, joint_actions, observation=observation,
    vessel_index=0, client=client,
    allowed_destination_mask=0b111, allowed_speed_mask=0b111,
)
```

The example masks authorize three configured ports and all three speed levels.
They are explicit host inputs, not inferred permissions. One selected vessel
is guarded in this API; other vessel decisions remain the host's responsibility.
The environment must be owned by one thread across observation, inference, and
application. The host also compares observation and route/gate state before
and after the exchange.

On rejection, disconnect, or expiry, `NoCommandError` prevents `env.step`.
**Action 0 is destination 0 at speed factor 0.5. It is never a stop command.**
Pausing a simulator is not a physical-vessel stopping procedure.

## USB preparation

The provisional board is **ESP32-S3-DevKitC-1-N8R8** with 8 MB flash and 8 MB
Octal PSRAM. [Hardware selection](docs/hardware.md) explains the exact variant,
interfaces, and measurements needed before a carrier PCB.

The [firmware guide](firmware/README.md) pins ESP-IDF v5.4.2 and gives build
instructions. The `CAPU prototype` GitHub workflow separately checks native
behavior and cross-compiles the ESP32 wrapper. A successful cross-build is not
flashing or hardware verification. Its artifacts include binary hashes.

After the board is qualified, flashed, and reset, the following explicit local
device path can run the same fixture over native USB:

```sh
python -m capu.demo --serial /dev/cu.usbmodemDEVICE --report capu-artifacts/usb-demo.json
```

Replace `DEVICE` with the actual local port. No device discovery, purchase,
flashing, or physical connection is performed by the native verification.
Use the board's native USB port for CAPU; diagnostic logs use UART0. A new host
session requires resetting the board; reopening its serial port alone is not
a reset. The report conservatively retains `hardware_verified: false` until
board identity, firmware identity, timing and fault evidence are independently
reviewed. No actuator is connected in this stage.

## Specification and evidence

- [Prototype specification](docs/specification.md)
- [Wire format and state rules](docs/protocol.md)
- [Hardware choice and bench measurements](docs/hardware.md)
- [Inspected source and known limitations](../docs/source-audit.md)
- [Initial native verification](evidence/validation.json)
- [Source-method replay evidence](evidence/native-demo.json)

The next release gate is an identified policy artifact and its complete
observation/action contract, followed by an actual USB board run. PCB layout
follows measured compute, power, connector, and mechanical requirements.
