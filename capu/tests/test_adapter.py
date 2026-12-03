"""Source-semantics checks; no trained policy or physical device is used."""

import math
from types import SimpleNamespace
import unittest

from capu.adapter import (
    NO_COMMAND,
    decode_action,
    encode_action,
    export_request_fields,
    extract_vessel_observation,
    source_observation,
)


def make_env(*, step=0, status="IDLE", ports=8):
    state = {
        "status": status,
        "current_port": 1,
        "high_level_directive": 2,
        "chosen_speed_factor": 0.75,
        "destination_port": 4 if status == "TRAVELING" else -1,
        "remaining_distance": 123.5,
        "current_speed": 15.0,
        "total_fuel_used_episode": 12.5,
        "queue_time": 3.0,
    }
    return SimpleNamespace(
        num_ports=ports,
        num_vessels=1,
        vessel_states=[state],
        current_step=step,
        hl_update_interval=5,
        max_steps=50,
        global_emissions=12.5,
    )


class ActionDecodingTests(unittest.TestCase):
    def test_source_ties_to_even_and_round_then_clamp(self):
        for raw, expected in [
            (-100, 0), (-1.5, 0), (-0.5, 0), (0.5, 0), (1.5, 2),
            (2.5, 2), (3.5, 4), (22.5, 22), (23.5, 23), (1e300, 23),
        ]:
            with self.subTest(raw=raw):
                result = decode_action(raw, 8)
                self.assertEqual(result.code, expected)
                self.assertEqual(result.destination, expected // 3)
                self.assertEqual(result.speed_index, expected % 3)

    def test_every_valid_destination_speed_round_trips(self):
        for ports in (1, 8, 16, 32):
            for destination in range(ports):
                for speed in range(3):
                    code = encode_action(destination, speed, ports)
                    result = decode_action(float(code), ports)
                    self.assertEqual((result.destination, result.speed_index), (destination, speed))

    def test_invalid_raw_values_never_become_action_zero(self):
        for raw in (math.nan, math.inf, -math.inf, True, False, "0", None, NO_COMMAND):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    decode_action(raw, 8)

    def test_no_command_is_separate_from_valid_zero(self):
        self.assertIs(export_request_fields(None, 0, NO_COMMAND, 0, 0), NO_COMMAND)
        self.assertNotEqual(NO_COMMAND, 0)
        result = export_request_fields(make_env(), 0, 0, 0xFF, 7)
        self.assertEqual(result["proposed_destination"], 0)
        self.assertEqual(result["proposed_speed_index"], 0)
        with self.assertRaises(ValueError):
            encode_action(NO_COMMAND, 0, 8)


class HierarchyTests(unittest.TestCase):
    def test_destination_is_held_between_high_level_gates(self):
        result = export_request_fields(make_env(step=4), 0, 10, 0xFF, 7)
        self.assertFalse(result["directive_update_due"])
        self.assertEqual(result["proposed_destination"], 3)
        self.assertEqual(result["effective_directive"], 2)
        self.assertEqual(result["effective_destination"], 2)
        self.assertEqual(result["proposed_speed_index"], 1)

    def test_destination_updates_at_gate(self):
        result = export_request_fields(make_env(step=5), 0, 10, 0xFF, 7)
        self.assertTrue(result["directive_update_due"])
        self.assertEqual(result["effective_directive"], 3)

    def test_active_voyage_survives_changed_directive(self):
        result = export_request_fields(make_env(step=5, status="TRAVELING"), 0, 10, 0xFF, 7)
        self.assertEqual(result["current_port"], -1)
        self.assertEqual(result["active_destination"], 4)
        self.assertEqual(result["previous_directive"], 2)
        self.assertEqual(result["effective_directive"], 3)
        self.assertEqual(result["effective_destination"], 4)

    def test_queue_is_distinct_from_travel(self):
        result = export_request_fields(make_env(step=5, status="QUEUING"), 0, 10, 0xFF, 7)
        self.assertEqual(result["status"], 1)
        self.assertEqual(result["current_port"], 1)
        self.assertEqual(result["active_destination"], -1)

    def test_zero_masks_are_available_for_rejection_tests(self):
        result = export_request_fields(make_env(), 0, 10, 0, 0)
        self.assertEqual(result["allowed_destination_mask"], 0)
        self.assertEqual(result["allowed_speed_mask"], 0)

    def test_invalid_state_or_wire_bounds_rejected(self):
        cases = [
            ("num_ports", 0), ("num_ports", 33), ("num_ports", True),
            ("current_step", -1), ("current_step", 2**32),
            ("hl_update_interval", 0), ("hl_update_interval", 65536),
            ("num_vessels", 2),
        ]
        for name, value in cases:
            with self.subTest(field=name, value=value):
                env = make_env()
                setattr(env, name, value)
                with self.assertRaises(ValueError):
                    export_request_fields(env, 0, 0, 0xFF, 7)
        for destination_mask, speed_mask in [(-1, 7), (256, 7), (255, 8), (255, True)]:
            with self.subTest(destination_mask=destination_mask, speed_mask=speed_mask):
                with self.assertRaises(ValueError):
                    export_request_fields(make_env(), 0, 0, destination_mask, speed_mask)
        env = make_env(status="TRAVELING")
        env.vessel_states[0]["destination_port"] = -1
        with self.assertRaises(ValueError):
            export_request_fields(env, 0, 0, 255, 7)


class ObservationTests(unittest.TestCase):
    def test_exact_order_for_idle_and_travel(self):
        idle = make_env(step=4)
        self.assertEqual(source_observation(idle), (0., 1., 2., .75, 12.5, 3., 0., 0., 12.5, 46.))
        traveling = make_env(step=4, status="TRAVELING")
        self.assertEqual(source_observation(traveling), (2., -1., 2., .75, 12.5, 3., 123.5, 15., 12.5, 46.))

    def test_departure_speed_is_preserved_without_invented_correction(self):
        env = make_env(status="TRAVELING")
        env.vessel_states[0]["chosen_speed_factor"] = .5
        self.assertEqual(source_observation(env)[7], 15.)

    def test_fleet_blocks_then_global_values(self):
        env = make_env()
        env.num_vessels = 2
        env.vessel_states.append(dict(make_env(status="TRAVELING").vessel_states[0]))
        observation = source_observation(env)
        self.assertEqual(len(observation), 18)
        local = extract_vessel_observation(observation, 2, 1)
        self.assertEqual(local["status_code"], 2.)
        self.assertEqual(local["current_port"], -1.)
        self.assertEqual(local["remaining_distance"], 123.5)
        self.assertEqual(local["global_emissions"], 12.5)
        self.assertEqual(local["steps_left"], 50.)

    def test_incomplete_nested_and_nonfinite_observations_rejected(self):
        valid = source_observation(make_env())
        for value in (valid[:-1], (valid,), valid[:3] + (math.nan,) + valid[4:]):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    extract_vessel_observation(value, 1, 0)
        with self.assertRaises(ValueError):
            extract_vessel_observation(valid, 1, 1)


if __name__ == "__main__":
    unittest.main()
