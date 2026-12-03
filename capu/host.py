"""Host-owned freshness checks and explicit process / POSIX USB transports.

No serial ports are enumerated or opened unless the caller supplies a path.
No failed transaction is retried or translated into action code zero.
"""

from dataclasses import dataclass
import math
import os
import secrets
import select
import subprocess
import time

from .protocol import (HEADER, MAGIC, RESPONSE_BYTES, RESPONSE_TYPE, VERSION,
                       ProtocolError, Result, decode_response, encode_request)


class NoCommandError(RuntimeError):
    """The host must not advance the simulator using this transaction."""


@dataclass(frozen=True)
class Exchange:
    decision: object
    round_trip_ns: int
    observation_age_ns: int
    transport: str


@dataclass(frozen=True)
class ObservationSnapshot:
    captured_at_ns: int
    signature: tuple


def _state_signature(env):
    from .adapter import source_observation
    return (source_observation(env), tuple(state["destination_port"] for state in env.vessel_states),
            env.current_step, env.hl_update_interval, env.num_ports, env.num_vessels)


def capture_observation(env, *, clock=time.monotonic_ns):
    """Capture before policy calculation; the deadline includes that calculation.

    The caller owns the environment throughout snapshot, inference, and the
    guarded step. Its policy should consume the observation in signature[0].
    """
    captured_at = clock()
    return ObservationSnapshot(captured_at, _state_signature(env))


class FDChannel:
    """One bounded byte stream. Unframed boot text is skipped, never evaluated."""

    label = "file_descriptors"

    def __init__(self, read_fd, write_fd):
        self.read_fd, self.write_fd = read_fd, write_fd
        self.buffer = bytearray()

    @staticmethod
    def _remaining(deadline_ns):
        remaining = (deadline_ns - time.monotonic_ns()) / 1e9
        if remaining <= 0:
            raise TimeoutError("response deadline expired")
        return remaining

    def write(self, data, deadline_ns):
        view = memoryview(data)
        while view:
            if not select.select([], [self.write_fd], [], self._remaining(deadline_ns))[1]:
                raise TimeoutError("write deadline expired")
            try:
                written = os.write(self.write_fd, view)
            except BlockingIOError:
                continue
            if written <= 0:
                raise OSError("transport closed during write")
            view = view[written:]

    def read_response(self, deadline_ns):
        while True:
            start = self.buffer.find(MAGIC)
            if start >= 0:
                del self.buffer[:start]
                if len(self.buffer) >= HEADER.size:
                    _, version, kind, size, _, _ = HEADER.unpack_from(self.buffer)
                    if version != VERSION or kind != RESPONSE_TYPE or size != 16:
                        raise ProtocolError("unexpected frame on response channel")
                    if len(self.buffer) >= RESPONSE_BYTES:
                        result = bytes(self.buffer[:RESPONSE_BYTES])
                        del self.buffer[:RESPONSE_BYTES]
                        return result
            elif len(self.buffer) > 3:
                del self.buffer[:-3]
            ready = select.select([self.read_fd], [], [], self._remaining(deadline_ns))[0]
            if not ready:
                raise TimeoutError("response deadline expired")
            try:
                chunk = os.read(self.read_fd, 256)
            except BlockingIOError:
                continue
            if not chunk:
                raise OSError("transport disconnected")
            self.buffer.extend(chunk)
            if len(self.buffer) > 512:
                raise ProtocolError("response buffer limit exceeded")


class ProcessChannel(FDChannel):
    label = "native_process_emulation"

    def __init__(self, executable):
        self.process = subprocess.Popen([str(executable)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        bufsize=0)
        super().__init__(self.process.stdout.fileno(), self.process.stdin.fileno())
        os.set_blocking(self.read_fd, False)
        os.set_blocking(self.write_fd, False)

    def close(self):
        if self.process.stdin:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=1)
        if self.process.stdout:
            self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class SerialChannel(FDChannel):
    """macOS/Linux CDC-ACM device. Hardware use remains unverified until measured."""

    label = "usb_serial_unqualified"

    def __init__(self, path):
        if not str(path).startswith("/dev/"):
            raise ValueError("supply an explicit /dev/ serial device path")
        import termios
        import tty
        fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            self.original_attributes = termios.tcgetattr(fd)
            tty.setraw(fd, termios.TCSANOW)
            attrs = termios.tcgetattr(fd)
            attrs[4] = attrs[5] = termios.B115200
            attrs[2] |= termios.CLOCAL | termios.CREAD
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            termios.tcflush(fd, termios.TCIFLUSH)
        except BaseException:
            os.close(fd)
            raise
        self.path = str(path)
        super().__init__(fd, fd)

    def close(self):
        import termios
        try:
            termios.tcsetattr(self.read_fd, termios.TCSANOW, self.original_attributes)
        finally:
            os.close(self.read_fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Client:
    """Exactly one outstanding request; transport faults end the session."""

    def __init__(self, channel, *, response_budget_ms=100, max_observation_age_ms=100,
                 session=None, clock=time.monotonic_ns):
        for value in (response_budget_ms, max_observation_age_ms):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError("timing budgets must be finite and positive")
        self.channel = channel
        self.response_budget_ns = int(response_budget_ms * 1e6)
        self.max_observation_age_ns = int(max_observation_age_ms * 1e6)
        if min(self.response_budget_ns, self.max_observation_age_ns) < 1:
            raise ValueError("timing budget is below clock resolution")
        self.session = session if session is not None else (secrets.randbits(32) or 1)
        if type(self.session) is not int or not 1 <= self.session <= 0xFFFFFFFF:
            raise ValueError("session must be a nonzero uint32 integer")
        self.sequence = 0
        self.clock = clock
        self.failed = False

    def exchange(self, request, *, observed_at_ns):
        if self.failed:
            raise NoCommandError("session ended; reset the device and open a new session")
        start = self.clock()
        if (type(observed_at_ns) is not int or observed_at_ns > start
                or start - observed_at_ns >= self.max_observation_age_ns):
            self.failed = True
            raise NoCommandError("observation is stale or has an invalid host timestamp")
        if self.sequence >= 0xFFFFFFFF:
            self.failed = True
            raise NoCommandError("sequence exhausted; reset device and open a new session")
        self.sequence += 1
        deadline = min(start + self.response_budget_ns,
                       observed_at_ns + self.max_observation_age_ns)
        try:
            frame = encode_request(request, self.session, self.sequence)
            self.channel.write(frame, deadline)
            reply = self.channel.read_response(deadline)
            end = self.clock()
            if end >= deadline:
                raise TimeoutError("response arrived after its deadline")
            decision = decode_response(reply, request=request, session=self.session,
                                       sequence=self.sequence)
            if decision.result in (Result.REPLAY, Result.SESSION_MISMATCH):
                self.failed = True
            return Exchange(decision, end - start, end - observed_at_ns, self.channel.label)
        except (OSError, TimeoutError, ProtocolError, ValueError) as exc:
            self.failed = True
            raise NoCommandError(str(exc)) from exc


def apply_guarded_step(env, actions, *, observation, vessel_index, client,
                       allowed_destination_mask, allowed_speed_mask=7):
    """Guard one component of a joint action, then advance the original environment.

    The caller owns a single-threaded environment for this transaction. Other
    vessel components remain the host policy's responsibility. A rejection or
    timeout raises before env.step: it never fabricates a physical stop command.
    """
    from .adapter import NO_COMMAND, decode_action, export_request_fields
    from .protocol import Request
    if not isinstance(observation, ObservationSnapshot):
        raise ValueError("capture an ObservationSnapshot before calculating actions")
    if observation.signature != _state_signature(env):
        client.failed = True
        raise NoCommandError("environment differs from the observation used by the policy")
    if len(actions) != env.num_vessels:
        raise ValueError("joint action vector length does not match the environment")
    if any(action is NO_COMMAND for action in actions):
        raise NoCommandError("joint action contains NO_COMMAND")
    applied = [decode_action(action, env.num_ports).code for action in actions]
    observed_at = observation.captured_at_ns
    fields = export_request_fields(env, vessel_index, applied[vessel_index],
                                   allowed_destination_mask, allowed_speed_mask)
    request = Request.from_fields(fields)
    exchange = client.exchange(request, observed_at_ns=observed_at)
    if not exchange.decision.accepted:
        raise NoCommandError(exchange.decision.result.name)
    applied[vessel_index] = exchange.decision.action_code
    current = Request.from_fields(export_request_fields(
        env, vessel_index, applied[vessel_index], allowed_destination_mask,
        allowed_speed_mask))
    if current != request or observation.signature != _state_signature(env):
        client.failed = True
        raise NoCommandError("environment changed while awaiting the device")
    # Account for host processing between response validation and application.
    if client.clock() - observed_at >= client.max_observation_age_ns:
        client.failed = True
        raise NoCommandError("observation expired before simulator application")
    return env.step(applied), exchange
