"""Reproduce the CAPU native verification and write explicit evidence."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from .adapter import SOURCE_COMMIT, SOURCE_SHA256
from .demo import run
from .host import ProcessChannel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("capu-artifacts"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    source_path = root / "EcoFairCHMARL.py"
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("reviewed upstream source bytes changed")
    suite = unittest.defaultTestLoader.discover(str(root / "capu/tests"))
    with (output / "tests.txt").open("w") as log:
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise RuntimeError("required checks failed or were skipped; inspect tests.txt")
    executable = output / "capu_native"
    build = subprocess.run(["sh", str(root / "capu/firmware/build_native.sh"), str(executable)],
                           capture_output=True, text=True, check=True)
    (output / "build.txt").write_text(build.stdout + build.stderr)
    with ProcessChannel(executable) as channel:
        report = run(channel, steps=60)
    (output / "native-demo.json").write_text(json.dumps(report, indent=2) + "\n")
    compiler = subprocess.check_output([os.environ.get("CC", "cc"), "--version"], text=True).splitlines()[0]
    sources = {}
    for path in sorted((root / "capu").rglob("*")):
        if not path.is_file() or any(part in ("build", "__pycache__", "evidence") for part in path.parts):
            continue
        if path.suffix in (".py", ".c", ".h", ".sh", ".txt") or path.name == "sdkconfig.defaults":
            sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = {
        "schema": "capu-native-validation-v1", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": SOURCE_COMMIT, "source_sha256": SOURCE_SHA256,
        "upstream_source_unchanged": True, "unit_tests": result.testsRun,
        "unit_failures": len(result.failures), "unit_errors": len(result.errors),
        "unit_skipped": len(result.skipped), "native_c_strict_build": True,
        "random_semantic_cases_in_unit_suite": 512,
        "source_method_replay_steps": report["matched_steps"],
        "source_method_parity": report["observation_and_reward_parity"],
        "trace_sha256": report["source_fixture_trace_sha256"],
        "compiler": compiler, "binary_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
        "sdk_cross_build": "separate CI job; not tested by this command",
        "physical_hardware_verified": False, "learned_policy_loaded": False,
        "energy_measured": False, "sources_sha256": sources,
    }
    (output / "validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "sources_sha256"}, indent=2))


if __name__ == "__main__":
    main()
