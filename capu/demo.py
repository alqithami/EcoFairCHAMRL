"""Replay scripted source-fixture commands through the native or USB endpoint."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys

from .adapter import SOURCE_COMMIT, SOURCE_SHA256, source_observation
from .host import Client, ProcessChannel, SerialChannel, apply_guarded_step, capture_observation
from .source_probe import make_source_probe


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))]


def run(channel, *, steps=60, source_path=None):
    import numpy as np
    if not 1 <= steps <= 10000:
        raise ValueError("steps must be within 1..10000")
    guarded = make_source_probe(source_path, max_steps=steps)
    reference = make_source_probe(source_path, max_steps=steps)
    client = Client(channel)
    latencies, trace = [], []
    for step in range(steps):
        observation = capture_observation(guarded)
        # Deliberate protocol fixture, not learned inference or an optimized policy.
        destination = (step // 10 + 1) % 3
        actions = [float(destination * 3 + step % 3), float(((destination + 1) % 3) * 3 + (step + 1) % 3)]
        before = guarded._get_obs()
        np.testing.assert_array_equal(np.asarray(source_observation(guarded), dtype=np.float32), before)
        (got_obs, got_reward, got_done, got_truncated, got_info), exchange = apply_guarded_step(
            guarded, actions, observation=observation, vessel_index=0, client=client,
            allowed_destination_mask=7, allowed_speed_mask=7)
        want_obs, want_reward, want_done, want_truncated, want_info = reference.step(actions)
        np.testing.assert_array_equal(got_obs, want_obs)
        if (got_reward, got_done, got_truncated, got_info) != (want_reward, want_done, want_truncated, want_info):
            raise AssertionError("guarded execution diverged from unchanged source method")
        latencies.append(exchange.round_trip_ns)
        decision = asdict(exchange.decision)
        decision["result"] = exchange.decision.result.name
        # Session is run-specific and not scientific evidence of a policy identity.
        decision.pop("session")
        trace.append({"step": step, "joint_scripted_action": actions,
                      "decision": decision, "source_observation_after": got_obs.tolist(),
                      "round_trip_ns": exchange.round_trip_ns})
    stable_trace = [{k: v for k, v in row.items() if k != "round_trip_ns"} for row in trace]
    digest = hashlib.sha256(json.dumps(stable_trace, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    report = {
        "schema": "capu-probe-result-v1", "transport": channel.label,
        "source_commit": SOURCE_COMMIT, "source_sha256": SOURCE_SHA256,
        "workload": "scripted-protocol-fixture", "learned_policy_loaded": False,
        "hardware_verified": False, "physical_actuation": False,
        "simulator_scope": "hash-verified source step/observation methods in a deterministic fixture",
        "guarded_vessel_index": 0, "fleet_vessels": 2, "ports": 3,
        "matched_steps": steps, "observation_and_reward_parity": True,
        "source_fixture_trace_sha256": digest,
        "timing_scope": "host end-to-end process/serial round trip; not inference time or worst-case proof",
        "timing_ms": {"median": statistics.median(latencies) / 1e6,
                      "p95": percentile(latencies, 0.95) / 1e6,
                      "max_observed": max(latencies) / 1e6},
        "response_budget_ms": 100, "max_observation_age_ms": 100,
        "power_measured": False, "platform": platform.platform(),
        "python": sys.version.split()[0], "trace": trace,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    transport = parser.add_mutually_exclusive_group(required=True)
    transport.add_argument("--native", type=Path, help="compiled native endpoint executable")
    transport.add_argument("--serial", help="explicit /dev/ USB serial path after board reset")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    channel = ProcessChannel(args.native.resolve()) if args.native else SerialChannel(args.serial)
    with channel:
        report = run(channel, steps=args.steps)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "trace"}, indent=2))


if __name__ == "__main__":
    main()
