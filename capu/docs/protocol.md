# CAPU v1 wire protocol

Status: implemented in `capu/protocol.py` and `firmware/core/`. All multibyte
fields are little-endian integers. The transport is a local USB byte stream or
a native process used for verification. CRC-32/IEEE detects accidental data
corruption; it is not authentication. The host supplies state and permissions.

## Frame header and checksum

| Byte offset | Size | Field | Rule |
| ---: | ---: | --- | --- |
| 0 | 4 | Magic | ASCII `CAPU` |
| 4 | 1 | Version | 1 |
| 5 | 1 | Type | 1 request, 2 response |
| 6 | 2 | Payload length | 24 request, 16 response |
| 8 | 4 | Session | Nonzero uint32, new random value per host session |
| 12 | 4 | Sequence | First request 1, then strictly increasing without wrap |
| 16 | variable | Payload | Fixed layout below |
| last 4 | 4 | CRC-32 | Same result as `zlib.crc32(header + payload)` |

Total sizes are 44 bytes/request and 36 bytes/response. C uses explicit byte
decoding, not packed structs or host endianness. The request scanner buffers at
most 44 bytes; the host response scanner has a 512-byte bound.

## Request payload

Python format: `<HHIHBBhhhHI` (24 bytes). Offsets below start at payload byte 0.

| Offset | Type | Name | Meaning |
| ---: | --- | --- | --- |
| 0 | uint16 | vessel_index | Index of the selected vessel |
| 2 | uint16 | num_ports | 1..32; IDs are 0..num_ports-1 |
| 4 | uint32 | step | Current simulation step before application |
| 8 | uint16 | hl_update_interval | Positive destination-update interval |
| 10 | uint8 | status | 0 idle, 1 queuing, 2 traveling |
| 11 | uint8 | allowed_speed_mask | Bits 0..2 permit factors 0.5, 0.75, 1.0 |
| 12 | int16 | current_port | Valid port unless traveling, then -1 |
| 14 | int16 | previous_directive | Current high-level directive |
| 16 | int16 | active_destination | Committed route while traveling; otherwise -1 |
| 18 | uint16 | proposed_code | Host round-then-clamp result, 0..3*num_ports-1 |
| 20 | uint32 | allowed_destination_mask | One permission bit per configured port |

Unused mask bits must be zero. Zero permission masks are well-formed and reject
all corresponding commands. Floating PPO actions are converted on the host
using Python ties-to-even rounding, then clamped as in the inspected source.
C does not re-round a float or reinterpret action zero.

## Decision semantics

The proposed destination is `proposed_code // 3`; speed index is
`proposed_code % 3`. At `step % hl_update_interval == 0`, the effective directive
is the proposed destination. At other steps it remains the previous directive.
For a traveling vessel the effective destination remains `active_destination`.
For another state it equals the effective directive. The latter is a target,
not proof that the source will depart immediately: queuing behavior remains in
the source simulator.

Both effective directive and effective destination must be permitted, and the
selected speed bit must be permitted. The validator does not evaluate berth
capacity, collision risk, environmental state, a global emission budget, or
fairness guarantees. Those are outside this payload and current claim.

## Response payload

Python format: `<HBBhhHHI` (16 bytes).

| Offset | Type | Name |
| ---: | --- | --- |
| 0 | uint16 | Echoed vessel_index |
| 2 | uint8 | Result |
| 3 | uint8 | Speed index |
| 4 | int16 | Effective directive |
| 6 | int16 | Effective destination |
| 8 | uint16 | Accepted action code |
| 10 | uint16 | Reserved, must be zero |
| 12 | uint32 | Echoed simulation step |

Result values: 0 ACCEPT; 1 BAD_REQUEST; 2 DESTINATION_DENIED; 3 SPEED_DENIED;
4 REPLAY; 5 SESSION_MISMATCH. Every nonzero result has speed 255, directive -1,
destination -1, and action 65535. The Python client exposes these as `None`.
No rejected response has a numerical simulator action. Accepted responses must
match the requested session, sequence, vessel, step, code, and independently
derived semantics. A bad response terminates the host session.

## Session and failure behavior

The endpoint is unbound after startup/reset. A checksum-valid, correctly framed
request with nonzero session and sequence 1 binds it. Semantic rejection still
consumes the sequence. Later sequence gaps are allowed, duplicates or older
values are rejected, and another session cannot replace a bound session.
Sequence 0xffffffff is terminal: reset before another session. Incorrect
framing/CRC does not mutate session state. A malformed zero-session request is
rejected without binding; the normal host never creates one.

The host has one outstanding request. Observation capture uses the host's
monotonic clock before inference. Initial engineering budgets are 100 ms from
observation capture to application and 100 ms for a request/response. The
earlier deadline wins. These are configurable lab targets, not established
port-control deadlines. A stale observation is rejected before transmission.
The host checks freshness again at response and before simulator application.
The device cannot compare a host timestamp to its own clock; it makes no
device-side freshness guarantee.

The caller owns the environment across capture, inference and application.
The immutable snapshot covers all source observation values, active routes,
step, hierarchy interval, and fleet/port dimensions, and is compared before
and after exchange. Custom clocks are intended for deterministic fake-channel
tests; real FD/USB channels use `time.monotonic_ns()`.

On a failed transaction the host produces no command and does not advance the
simulator. It does not retry, silently reconnect, or convert failure to code 0.
The embedded program does not drive physical actuators. Any later physical
control design needs its own stopping behavior and independent validation.
