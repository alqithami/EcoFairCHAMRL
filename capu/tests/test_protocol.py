import dataclasses
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest
import zlib

from capu.protocol import (CRC, HEADER, RESPONSE, Request, ProtocolError, Result,
                           decode_request, decode_response, encode_request)


def request(**changes):
    base = Request(0, 3, 0, 5, 0, 7, 0, 0, -1, 5, 7)
    return dataclasses.replace(base, **changes)


def response_frame(req, *, session=7, sequence=1, result=0, speed=2,
                   directive=1, destination=1, code=5, reserved=0, vessel=None, step=None):
    payload = RESPONSE.pack(req.vessel_index if vessel is None else vessel,
                            result, speed, directive, destination, code, reserved,
                            req.step if step is None else step)
    frame = HEADER.pack(b"CAPU", 1, 2, len(payload), session, sequence) + payload
    return frame + CRC.pack(zlib.crc32(frame))


class ProtocolTests(unittest.TestCase):
    def test_roundtrip_integer_boundary_fields(self):
        req = request(vessel_index=65535, num_ports=32, step=0xFFFFFFFF,
                      current_port=31, previous_directive=31, proposed_code=95,
                      allowed_destination_mask=0xFFFFFFFF)
        frame = encode_request(req, 0xFFFFFFFF, 0xFFFFFFFF)
        self.assertEqual(len(frame), 44)
        self.assertEqual(decode_request(frame), (0xFFFFFFFF, 0xFFFFFFFF, req))

    def test_wire_rejects_float_boolean_and_overflow(self):
        for req in (request(step=True), request(step=1.0), request(step=1 << 32),
                    request(current_port=-32769)):
            with self.subTest(req=req), self.assertRaises(ProtocolError):
                encode_request(req, 7, 1)

    def test_valid_response_matches_expected_decision(self):
        req = request()
        decision = decode_response(response_frame(req), request=req, session=7, sequence=1)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.action_code, 5)

    def test_response_identity_and_semantic_corruption_are_rejected(self):
        req = request()
        changes = ({"session": 8}, {"sequence": 2}, {"vessel": 1}, {"step": 1},
                   {"reserved": 1}, {"result": 99}, {"speed": 0}, {"code": 0},
                   {"directive": 2}, {"destination": 2})
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ProtocolError):
                decode_response(response_frame(req, **change), request=req, session=7, sequence=1)

    def test_response_crc_and_length_are_required(self):
        req = request()
        good = response_frame(req)
        for frame in (good[:-1], good + b"x", good[:-1] + bytes([good[-1] ^ 1])):
            with self.assertRaises(ProtocolError):
                decode_response(frame, request=req, session=7, sequence=1)

    def test_rejection_contains_no_action_including_zero(self):
        req = request()
        for result in range(1, 6):
            reply = response_frame(req, result=result, speed=255, directive=-1,
                                   destination=-1, code=65535)
            decision = decode_response(reply, request=req, session=7, sequence=1)
            self.assertFalse(decision.accepted)
            self.assertIsNone(decision.action_code)
        with self.assertRaises(ProtocolError):
            decode_response(response_frame(req, result=2, code=0), request=req, session=7, sequence=1)

    def test_forged_accept_cannot_override_permission_mask(self):
        req = request(allowed_destination_mask=1)
        with self.assertRaises(ProtocolError):
            decode_response(response_frame(req), request=req, session=7, sequence=1)


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.executable = Path(cls.temporary.name) / "capu_native"
        firmware = Path(__file__).resolve().parents[1] / "firmware"
        subprocess.run([os.environ.get("CC", "cc"), "-std=c99", "-O2", "-Wall",
                        "-Wextra", "-Werror", "-pedantic", "-I", str(firmware / "core"),
                        str(firmware / "core/capu_core.c"), str(firmware / "core/capu_stream.c"),
                        str(firmware / "native/main.c"), "-o", str(cls.executable)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def exchange_bytes(self, data):
        completed = subprocess.run([str(self.executable)], input=data, capture_output=True,
                                   timeout=5, check=True)
        self.assertEqual(completed.stderr, b"")
        self.assertEqual(len(completed.stdout) % 36, 0)
        return [completed.stdout[i:i + 36] for i in range(0, len(completed.stdout), 36)]

    def test_source_action_zero_is_accepted_as_real_command(self):
        req = request(current_port=2, previous_directive=2, proposed_code=0)
        reply, = self.exchange_bytes(encode_request(req, 7, 1))
        result = decode_response(reply, request=req, session=7, sequence=1)
        self.assertEqual((result.action_code, result.speed_index, result.effective_destination), (0, 0, 0))

    def test_active_route_and_future_directive_are_separate(self):
        req = request(status=2, current_port=-1, previous_directive=1,
                      active_destination=2, proposed_code=0)
        reply, = self.exchange_bytes(encode_request(req, 7, 1))
        result = decode_response(reply, request=req, session=7, sequence=1)
        self.assertEqual((result.effective_directive, result.effective_destination), (0, 2))

    def test_non_gate_request_uses_existing_directive(self):
        req = request(step=1, proposed_code=8, previous_directive=1,
                      allowed_destination_mask=2)
        reply, = self.exchange_bytes(encode_request(req, 7, 1))
        self.assertEqual(decode_response(reply, request=req, session=7, sequence=1).effective_directive, 1)

    def test_both_active_route_and_new_directive_need_permission(self):
        cases = [request(status=2, current_port=-1, active_destination=2,
                         proposed_code=0, allowed_destination_mask=mask) for mask in (1, 4)]
        frames = b"".join(encode_request(req, 7, index + 1) for index, req in enumerate(cases))
        for index, (req, reply) in enumerate(zip(cases, self.exchange_bytes(frames))):
            self.assertEqual(decode_response(reply, request=req, session=7,
                                             sequence=index + 1).result, Result.DESTINATION_DENIED)

    def test_all_invalid_payloads_and_zero_masks_fail_closed(self):
        variants = [dict(num_ports=0), dict(num_ports=33), dict(hl_update_interval=0),
                    dict(status=3), dict(allowed_speed_mask=8), dict(current_port=-1),
                    dict(previous_directive=3), dict(active_destination=0),
                    dict(proposed_code=9), dict(allowed_destination_mask=8),
                    dict(allowed_destination_mask=0), dict(allowed_speed_mask=0),
                    dict(status=2, current_port=-1, active_destination=-1)]
        requests = [request(**change) for change in variants]
        replies = self.exchange_bytes(b"".join(encode_request(req, 7, i + 1) for i, req in enumerate(requests)))
        self.assertEqual(len(replies), len(requests))
        for i, (req, reply) in enumerate(zip(requests, replies)):
            decision = decode_response(reply, request=req, session=7, sequence=i + 1)
            self.assertEqual(decision.result, req.expected_result()[0])
            self.assertIsNone(decision.action_code)

    def test_replay_session_switch_and_sequence_wrap_are_rejected(self):
        req = request()
        requests = [(7, 1), (7, 1), (8, 2), (7, 2), (7, 0xFFFFFFFF), (7, 1)]
        replies = self.exchange_bytes(b"".join(encode_request(req, *ids) for ids in requests))
        results = [decode_response(reply, request=req, session=s, sequence=q).result
                   for (s, q), reply in zip(requests, replies)]
        self.assertEqual(results, [Result.ACCEPT, Result.REPLAY, Result.SESSION_MISMATCH,
                                   Result.ACCEPT, Result.ACCEPT, Result.REPLAY])

    def test_first_sequence_must_be_one(self):
        req = request()
        replies = self.exchange_bytes(encode_request(req, 7, 3) + encode_request(req, 7, 1))
        self.assertEqual(decode_response(replies[0], request=req, session=7, sequence=3).result, Result.REPLAY)
        self.assertTrue(decode_response(replies[1], request=req, session=7, sequence=1).accepted)

    def test_corrupt_truncated_and_noisy_stream_recovers_without_binding(self):
        req = request()
        good = encode_request(req, 7, 1)
        corrupt = good[:-1] + bytes([good[-1] ^ 1])
        bad_version = bytearray(good)
        bad_version[4] = 99
        bad_length = bytearray(good)
        bad_length[6:8] = b"\xff\xff"
        data = b"boot text\r\n" + corrupt + bytes(bad_version) + bytes(bad_length) + good[:13] + good
        replies = self.exchange_bytes(data)
        self.assertEqual(len(replies), 1)
        self.assertTrue(decode_response(replies[0], request=req, session=7, sequence=1).accepted)
        self.assertEqual(self.exchange_bytes(corrupt + good[:13]), [])

    def test_random_valid_states_match_host_reference(self):
        rng = random.Random(20261203)
        requests = []
        for _ in range(512):
            ports = rng.choice((1, 3, 8, 16, 32))
            status = rng.randrange(3)
            requests.append(request(
                vessel_index=rng.randrange(65536), num_ports=ports,
                step=rng.randrange(30), hl_update_interval=rng.randrange(1, 11),
                status=status, allowed_speed_mask=rng.randrange(8),
                current_port=-1 if status == 2 else rng.randrange(ports),
                active_destination=rng.randrange(ports) if status == 2 else -1,
                previous_directive=rng.randrange(ports), proposed_code=rng.randrange(3 * ports),
                allowed_destination_mask=rng.getrandbits(ports)))
        replies = self.exchange_bytes(b"".join(encode_request(req, 7, i + 1) for i, req in enumerate(requests)))
        self.assertEqual(len(replies), len(requests))
        for i, (req, reply) in enumerate(zip(requests, replies)):
            self.assertEqual(decode_response(reply, request=req, session=7,
                                             sequence=i + 1).result, req.expected_result()[0])


if __name__ == "__main__":
    unittest.main()
