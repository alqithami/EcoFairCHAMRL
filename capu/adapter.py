"""Pure-Python adapter for the inspected EcoFairCHMARL environment.

This module describes the legacy source interface; it does not load a trained
policy or implement physical vessel control. Keep float-to-code conversion on
the host: Python's ties-to-even rounding must not be replaced with C roundf().
The resulting integer fields can be sent to CAPU's command validator.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import Enum
import math
from numbers import Integral, Real
from typing import Any, NamedTuple


SOURCE_COMMIT = "ca2856d5e20fc324eae9972293a6a8bf22a8ddc1"
SOURCE_BLOB = "b0b1eaf6fb7d84c0fff66a027014d7462dedb2ce"
SOURCE_SHA256 = "e08db632b6a1a391a26b9c921abfaa1a020331937d95683c1a409632747cc0c2"
SPEED_FACTORS = (0.5, 0.75, 1.0)
STATUS_CODES = {"IDLE": 0, "QUEUING": 1, "TRAVELING": 2}
VESSEL_FEATURES = (
    "status_code",
    "current_port",
    "high_level_directive",
    "chosen_speed_factor",
    "total_fuel_used_episode",
    "queue_time",
    "remaining_distance",
    "current_speed",
)
GLOBAL_FEATURES = ("global_emissions", "steps_left")


class NoCommand(Enum):
    """An absent command is outside the legacy numerical action space."""

    NO_COMMAND = "NO_COMMAND"


NO_COMMAND = NoCommand.NO_COMMAND


class DecodedAction(NamedTuple):
    code: int
    destination: int
    speed_index: int


def _integer(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if not minimum <= result <= maximum:
        raise ValueError(f"{name} must be in {minimum}..{maximum}")
    return result


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _attr(env: Any, name: str) -> Any:
    try:
        return getattr(env, name)
    except AttributeError as exc:
        raise ValueError(f"environment is missing {name}") from exc


def _field(state: Mapping[str, Any], name: str) -> Any:
    if name not in state:
        raise ValueError(f"vessel state is missing {name}")
    return state[name]


def _dimensions(env: Any) -> tuple[int, int, Sequence]:
    num_ports = _integer(_attr(env, "num_ports"), "num_ports", 1, 32)
    num_vessels = _integer(_attr(env, "num_vessels"), "num_vessels", 1, 65536)
    states = _attr(env, "vessel_states")
    if not isinstance(states, Sequence) or isinstance(states, (str, bytes)):
        raise ValueError("vessel_states must be a sequence")
    if len(states) != num_vessels:
        raise ValueError("vessel_states length differs from num_vessels")
    return num_ports, num_vessels, states


def _state(states: Sequence, index: int) -> Mapping[str, Any]:
    state = states[index]
    if not isinstance(state, Mapping):
        raise ValueError("each vessel state must be a mapping")
    return state


def _status(state: Mapping[str, Any]) -> int:
    value = _field(state, "status")
    if not isinstance(value, str) or value not in STATUS_CODES:
        raise ValueError("status must be IDLE, QUEUING, or TRAVELING")
    return STATUS_CODES[value]


def decode_action(raw_action: Real, num_ports: int) -> DecodedAction:
    """Apply the legacy round-then-clamp rule to one vessel's PPO scalar.

    All finite out-of-range values are clamped, as in the original source.
    NaN, infinity, booleans and nonnumeric inputs are rejected, never mapped
    to zero. Code zero is a valid routing/speed command, not a stop command.
    """
    ports = _integer(num_ports, "num_ports", 1, 32)
    raw = _finite(raw_action, "raw_action")
    code = max(0, min(int(round(raw)), ports * len(SPEED_FACTORS) - 1))
    return DecodedAction(code, code // len(SPEED_FACTORS), code % len(SPEED_FACTORS))


def encode_action(destination: int, speed_index: int, num_ports: int) -> int:
    """Encode only a valid destination/speed pair, never NO_COMMAND."""
    ports = _integer(num_ports, "num_ports", 1, 32)
    destination = _integer(destination, "destination", 0, ports - 1)
    speed_index = _integer(speed_index, "speed_index", 0, 2)
    return 3 * destination + speed_index


def source_observation(env: Any) -> tuple[float, ...]:
    """Mirror the source's flat 8*N+2 feature order without importing Gym.

    Python floats are used here to avoid a NumPy dependency. The source
    finally casts these values to float32; this helper is not a promise of
    bitwise float32 equivalence. It deliberately retains the source's stale
    departure-speed field and its fuel-valued global_emissions label.
    """
    ports, _, states = _dimensions(env)
    values: list[float] = []
    for index in range(len(states)):
        state = _state(states, index)
        status = _status(state)
        port = -1 if status == 2 else _integer(
            _field(state, "current_port"), "current_port", 0, ports - 1
        )
        directive = _integer(
            _field(state, "high_level_directive"), "high_level_directive", 0, ports - 1
        )
        factor = _finite(_field(state, "chosen_speed_factor"), "chosen_speed_factor")
        if factor not in SPEED_FACTORS:
            raise ValueError("chosen_speed_factor must be one of 0.5, 0.75, 1.0")
        fuel = _finite(_field(state, "total_fuel_used_episode"), "total_fuel_used_episode")
        queue = _finite(_field(state, "queue_time"), "queue_time")
        remaining = _finite(_field(state, "remaining_distance"), "remaining_distance") if status == 2 else 0.0
        speed = _finite(_field(state, "current_speed"), "current_speed") if status == 2 else 0.0
        values.extend((float(status), float(port), float(directive), factor, fuel, queue, remaining, speed))
    emissions = _finite(_attr(env, "global_emissions"), "global_emissions")
    max_steps = _integer(_attr(env, "max_steps"), "max_steps", 1, 0xFFFFFFFF)
    step = _integer(_attr(env, "current_step"), "current_step", 0, 0xFFFFFFFF)
    values.extend((emissions, float(max_steps - step)))
    return tuple(values)


def extract_vessel_observation(
    observation: Sequence[Real], num_vessels: int, vessel_index: int
) -> dict[str, float]:
    """Extract a vessel block and globals while checking the full flat shape."""
    count = _integer(num_vessels, "num_vessels", 1, 65536)
    index = _integer(vessel_index, "vessel_index", 0, count - 1)
    try:
        size = len(observation)
    except TypeError as exc:
        raise ValueError("observation must be a flat sequence") from exc
    if size != 8 * count + 2:
        raise ValueError(f"observation must contain exactly {8 * count + 2} values")
    values = tuple(_finite(value, f"observation[{i}]") for i, value in enumerate(observation))
    result = dict(zip(VESSEL_FEATURES, values[8 * index : 8 * index + 8]))
    result.update(zip(GLOBAL_FEATURES, values[-2:]))
    return result


def export_request_fields(
    env: Any,
    vessel_index: int,
    action: Real | NoCommand,
    allowed_destination_mask: int,
    allowed_speed_mask: int,
) -> dict[str, int | bool] | NoCommand:
    """Build validated source fields for the 24-byte CAPU request payload.

    ``action`` is a single vessel's raw scalar, not the fleet action array.
    No transport fields, freshness promises, or physical units are inferred.
    Masks may be zero: the device must reject a command with no authorized
    destination/speed. This function validates mask bounds but intentionally
    leaves action authorization to the validator.

    NO_COMMAND returns the same sentinel without manufacturing an action.
    Derived fields remain in the dictionary for reference comparisons. The
    transport encoder selects its explicit wire fields.
    """
    if action is NO_COMMAND:
        return NO_COMMAND
    ports, count, states = _dimensions(env)
    index = _integer(vessel_index, "vessel_index", 0, count - 1)
    step = _integer(_attr(env, "current_step"), "current_step", 0, 0xFFFFFFFF)
    interval = _integer(_attr(env, "hl_update_interval"), "hl_update_interval", 1, 65535)
    state = _state(states, index)
    status = _status(state)
    current_port = -1 if status == 2 else _integer(
        _field(state, "current_port"), "current_port", 0, ports - 1
    )
    previous = _integer(
        _field(state, "high_level_directive"), "high_level_directive", 0, ports - 1
    )
    active = _integer(_field(state, "destination_port"), "destination_port", 0, ports - 1) if status == 2 else -1
    destination_mask = _integer(
        allowed_destination_mask, "allowed_destination_mask", 0, (1 << ports) - 1
    )
    speed_mask = _integer(allowed_speed_mask, "allowed_speed_mask", 0, 7)
    decoded = decode_action(action, ports)
    update_due = step % interval == 0
    effective_directive = decoded.destination if update_due else previous
    effective_destination = active if status == 2 else effective_directive
    return {
        "vessel_index": index,
        "num_ports": ports,
        "step": step,
        "hl_update_interval": interval,
        "status": status,
        "allowed_speed_mask": speed_mask,
        "current_port": current_port,
        "previous_directive": previous,
        "active_destination": active,
        "proposed_code": decoded.code,
        "allowed_destination_mask": destination_mask,
        "proposed_destination": decoded.destination,
        "proposed_speed_index": decoded.speed_index,
        "directive_update_due": update_due,
        "effective_directive": effective_directive,
        "effective_destination": effective_destination,
    }
