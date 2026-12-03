import copy
from dataclasses import replace
import time
import unittest

from capu.adapter import NO_COMMAND, export_request_fields
from capu.host import Client, NoCommandError, apply_guarded_step, capture_observation
from capu.protocol import Request, decode_request
from capu.source_probe import make_source_probe
from test_protocol import request, response_frame


class FakeChannel:
    label = "test_fault_injection"

    def __init__(self, *, error=None, change=None, on_read=None):
        self.frames, self.error, self.change, self.on_read = [], error, change or {}, on_read

    def write(self, frame, deadline):
        self.frames.append(frame)

    def read_response(self, deadline):
        if self.error:
            raise self.error
        if self.on_read:
            self.on_read()
        session, sequence, req = decode_request(self.frames[-1])
        result, values = req.expected_result()
        if values is None:
            values = (255, -1, -1, 65535)
        fields = dict(session=session, sequence=sequence, result=int(result),
                      speed=values[0], directive=values[1], destination=values[2], code=values[3])
        fields.update(self.change)
        return response_frame(req, **fields)


class HostTests(unittest.TestCase):
    def test_stale_and_future_observations_do_not_send(self):
        for observation in (0, 200_000_001):
            channel = FakeChannel()
            client = Client(channel, clock=lambda: 200_000_000)
            with self.assertRaises(NoCommandError):
                client.exchange(request(), observed_at_ns=observation)
            self.assertEqual(channel.frames, [])
            self.assertTrue(client.failed)

    def test_late_response_is_not_applied_or_retried(self):
        times = iter((100_000_000, 200_000_000))
        channel = FakeChannel()
        client = Client(channel, clock=lambda: next(times))
        with self.assertRaises(NoCommandError):
            client.exchange(request(), observed_at_ns=100_000_000)
        with self.assertRaises(NoCommandError):
            client.exchange(request(), observed_at_ns=100_000_000)
        self.assertEqual(len(channel.frames), 1)

    def test_timeout_disconnect_and_wrong_reply_end_session(self):
        for channel in (FakeChannel(error=TimeoutError("late")),
                        FakeChannel(error=OSError("disconnect")),
                        FakeChannel(change={"sequence": 99})):
            client = Client(channel)
            with self.assertRaises(NoCommandError):
                client.exchange(request(), observed_at_ns=time.monotonic_ns())
            self.assertTrue(client.failed)

    def test_old_observation_shortens_response_budget(self):
        times = iter((150_000_000, 201_000_000))
        client = Client(FakeChannel(), clock=lambda: next(times))
        with self.assertRaises(NoCommandError):
            client.exchange(request(), observed_at_ns=100_000_000)

    def test_invalid_timing_and_session_are_rejected(self):
        for value in (0, -1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                Client(FakeChannel(), response_budget_ms=value)
        for value in (0, -1, 1 << 32, True):
            with self.assertRaises(ValueError):
                Client(FakeChannel(), session=value)

    def test_sequence_exhaustion_does_not_wrap(self):
        channel = FakeChannel()
        client = Client(channel)
        client.sequence = 0xFFFFFFFF
        with self.assertRaises(NoCommandError):
            client.exchange(request(), observed_at_ns=time.monotonic_ns())
        self.assertEqual(channel.frames, [])

    def test_no_command_sentinel_never_advances_source(self):
        env = make_source_probe()
        original = copy.deepcopy(env.vessel_states)
        with self.assertRaises(NoCommandError):
            apply_guarded_step(env, [NO_COMMAND, 5], observation=capture_observation(env), vessel_index=0,
                               client=Client(FakeChannel()), allowed_destination_mask=7)
        self.assertEqual(env.current_step, 0)
        self.assertEqual(env.vessel_states, original)

    def test_denied_command_never_advances_source(self):
        env = make_source_probe()
        original = copy.deepcopy(env.vessel_states)
        with self.assertRaises(NoCommandError):
            apply_guarded_step(env, [5, 8], observation=capture_observation(env), vessel_index=0,
                               client=Client(FakeChannel()), allowed_destination_mask=0)
        self.assertEqual(env.current_step, 0)
        self.assertEqual(env.vessel_states, original)

    def test_invalid_other_vessel_action_cannot_partially_mutate_source(self):
        env = make_source_probe()
        with self.assertRaises(ValueError):
            apply_guarded_step(env, [5, float("nan")], observation=capture_observation(env), vessel_index=0,
                               client=Client(FakeChannel()), allowed_destination_mask=7)
        self.assertEqual(env.current_step, 0)

    def test_environment_change_while_waiting_is_detected(self):
        env = make_source_probe()
        def mutate():
            env.vessel_states[0]["high_level_directive"] = 2
        with self.assertRaises(NoCommandError):
            apply_guarded_step(env, [5, 8], observation=capture_observation(env), vessel_index=0,
                               client=Client(FakeChannel(on_read=mutate)), allowed_destination_mask=7)
        self.assertEqual(env.current_step, 0)

    def test_valid_zero_can_move_source_vessel(self):
        env = make_source_probe()
        self.assertEqual(env.vessel_states[1]["current_port"], 1)
        _, exchange = apply_guarded_step(env, [2, 0], observation=capture_observation(env), vessel_index=1,
                                         client=Client(FakeChannel()), allowed_destination_mask=7)
        self.assertTrue(exchange.decision.accepted)
        self.assertEqual(env.vessel_states[1]["status"], "TRAVELING")
        self.assertEqual(env.vessel_states[1]["destination_port"], 0)
        self.assertEqual(env.vessel_states[1]["chosen_speed_factor"], 0.5)

    def test_policy_calculation_age_cannot_be_refreshed_by_guard(self):
        env = make_source_probe()
        observation = capture_observation(env, clock=lambda: 100_000_000)
        channel = FakeChannel()
        client = Client(channel, clock=lambda: 201_000_000)
        with self.assertRaises(NoCommandError):
            apply_guarded_step(env, [5, 8], observation=observation, vessel_index=0,
                               client=client, allowed_destination_mask=7)
        self.assertEqual(channel.frames, [])
        self.assertEqual(env.current_step, 0)

    def test_changed_policy_feature_during_exchange_prevents_application(self):
        env = make_source_probe()
        observation = capture_observation(env)
        def mutate():
            env.vessel_states[0]["total_fuel_used_episode"] = 10000
        with self.assertRaises(NoCommandError):
            apply_guarded_step(env, [5, 8], observation=observation, vessel_index=0,
                               client=Client(FakeChannel(on_read=mutate)), allowed_destination_mask=7)
        self.assertEqual(env.current_step, 0)

    def test_state_change_between_observation_and_exchange_is_rejected(self):
        env = make_source_probe()
        observation = capture_observation(env)
        env.vessel_states[1]["queue_time"] += 1
        channel = FakeChannel()
        with self.assertRaises(NoCommandError):
            apply_guarded_step(env, [5, 8], observation=observation, vessel_index=0,
                               client=Client(channel), allowed_destination_mask=7)
        self.assertEqual(channel.frames, [])
        self.assertEqual(env.current_step, 0)


if __name__ == "__main__":
    unittest.main()
