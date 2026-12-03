"""Bounded, little-endian CAPU v1 frames. All wire values are integers.

CRC detects transmission errors; it does not authenticate a sender. This
protocol is for an explicitly selected, local USB simulator connection.
"""

from dataclasses import dataclass
from enum import IntEnum
import struct
import zlib

MAGIC = b"CAPU"
VERSION = 1
REQUEST_TYPE = 1
RESPONSE_TYPE = 2
HEADER = struct.Struct("<4sBBHII")
REQUEST = struct.Struct("<HHIHBBhhhHI")
RESPONSE = struct.Struct("<HBBhhHHI")
CRC = struct.Struct("<I")
REQUEST_BYTES = HEADER.size + REQUEST.size + CRC.size
RESPONSE_BYTES = HEADER.size + RESPONSE.size + CRC.size

REQUEST_FIELDS = (
    "vessel_index", "num_ports", "step", "hl_update_interval", "status",
    "allowed_speed_mask", "current_port", "previous_directive",
    "active_destination", "proposed_code", "allowed_destination_mask",
)


class ProtocolError(ValueError):
    """A frame must not be used as a simulator command."""


class Result(IntEnum):
    ACCEPT = 0
    BAD_REQUEST = 1
    DESTINATION_DENIED = 2
    SPEED_DENIED = 3
    REPLAY = 4
    SESSION_MISMATCH = 5


@dataclass(frozen=True)
class Request:
    vessel_index: int
    num_ports: int
    step: int
    hl_update_interval: int
    status: int
    allowed_speed_mask: int
    current_port: int
    previous_directive: int
    active_destination: int
    proposed_code: int
    allowed_destination_mask: int

    @classmethod
    def from_fields(cls, fields):
        return cls(**{key: fields[key] for key in REQUEST_FIELDS})

    def values(self):
        values = tuple(getattr(self, key) for key in REQUEST_FIELDS)
        if any(type(value) is not int for value in values):
            raise ProtocolError("wire values must be integers, not floats or booleans")
        return values

    def expected_result(self):
        """Independent host check of the device's permitted output semantics."""
        self.values()
        ports = self.num_ports
        if not (0 <= self.vessel_index <= 65535 and 1 <= ports <= 32
                and 0 <= self.step <= 0xFFFFFFFF
                and 1 <= self.hl_update_interval <= 65535
                and self.status in (0, 1, 2)
                and 0 <= self.allowed_speed_mask <= 7
                and 0 <= self.proposed_code < ports * 3
                and 0 <= self.previous_directive < ports
                and 0 <= self.allowed_destination_mask < (1 << ports)):
            return Result.BAD_REQUEST, None
        if self.status == 2:
            if self.current_port != -1 or not 0 <= self.active_destination < ports:
                return Result.BAD_REQUEST, None
        elif not (0 <= self.current_port < ports and self.active_destination == -1):
            return Result.BAD_REQUEST, None
        directive = (self.proposed_code // 3
                     if self.step % self.hl_update_interval == 0
                     else self.previous_directive)
        destination = self.active_destination if self.status == 2 else directive
        speed = self.proposed_code % 3
        if not ((self.allowed_destination_mask >> directive) & 1
                and (self.allowed_destination_mask >> destination) & 1):
            return Result.DESTINATION_DENIED, None
        if not ((self.allowed_speed_mask >> speed) & 1):
            return Result.SPEED_DENIED, None
        return Result.ACCEPT, (speed, directive, destination, self.proposed_code)


@dataclass(frozen=True)
class Decision:
    session: int
    sequence: int
    vessel_index: int
    step: int
    result: Result
    speed_index: int | None
    effective_directive: int | None
    effective_destination: int | None
    action_code: int | None

    @property
    def accepted(self):
        return self.result == Result.ACCEPT


def _envelope(kind, payload, session, sequence):
    if (type(session) is not int or not 1 <= session <= 0xFFFFFFFF
            or type(sequence) is not int or not 1 <= sequence <= 0xFFFFFFFF):
        raise ProtocolError("session and sequence must be nonzero uint32 integers")
    data = HEADER.pack(MAGIC, VERSION, kind, len(payload), session, sequence) + payload
    return data + CRC.pack(zlib.crc32(data))


def encode_request(request, session, sequence):
    try:
        payload = REQUEST.pack(*request.values())
    except struct.error as exc:
        raise ProtocolError("request field exceeds its wire representation") from exc
    return _envelope(REQUEST_TYPE, payload, session, sequence)


def unpack_frame(frame, expected_type, expected_payload_size):
    expected_size = HEADER.size + expected_payload_size + CRC.size
    if len(frame) != expected_size:
        raise ProtocolError("incorrect frame length")
    magic, version, kind, size, session, sequence = HEADER.unpack_from(frame)
    if (magic != MAGIC or version != VERSION or kind != expected_type
            or size != expected_payload_size or session == 0 or sequence == 0):
        raise ProtocolError("incorrect frame header")
    if zlib.crc32(frame[:-4]) != CRC.unpack_from(frame, len(frame) - 4)[0]:
        raise ProtocolError("incorrect frame checksum")
    return session, sequence, frame[HEADER.size:-CRC.size]


def decode_request(frame):
    session, sequence, payload = unpack_frame(frame, REQUEST_TYPE, REQUEST.size)
    return session, sequence, Request(*REQUEST.unpack(payload))


def decode_response(frame, *, request, session, sequence):
    got_session, got_sequence, payload = unpack_frame(frame, RESPONSE_TYPE, RESPONSE.size)
    if (got_session, got_sequence) != (session, sequence):
        raise ProtocolError("response belongs to another session or request")
    vessel, raw_result, speed, directive, destination, code, reserved, step = RESPONSE.unpack(payload)
    if vessel != request.vessel_index or step != request.step or reserved != 0:
        raise ProtocolError("response identity or reserved field mismatch")
    try:
        result = Result(raw_result)
    except ValueError as exc:
        raise ProtocolError("unknown result code") from exc
    if result != Result.ACCEPT:
        if (speed, directive, destination, code) != (255, -1, -1, 65535):
            raise ProtocolError("rejected response contains a usable command")
        return Decision(session, sequence, vessel, step, result, None, None, None, None)
    expected_result, expected = request.expected_result()
    if expected_result != Result.ACCEPT or (speed, directive, destination, code) != expected:
        raise ProtocolError("device command disagrees with source semantics or permissions")
    return Decision(session, sequence, vessel, step, result, speed, directive, destination, code)
