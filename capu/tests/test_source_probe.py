import tempfile
from pathlib import Path
import unittest

import numpy as np

from capu.adapter import source_observation
from capu.source_probe import load_source_methods, make_source_probe


class SourceProbeTests(unittest.TestCase):
    def test_observation_order_and_float32_match_exact_source_method(self):
        env = make_source_probe()
        for step in range(25):
            np.testing.assert_array_equal(np.asarray(source_observation(env), dtype=np.float32), env._get_obs())
            env.step([float((step // 5 + 1) % 3 * 3 + step % 3), 2.0])

    def test_changed_source_is_refused_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "changed.py"
            path.write_text("raise RuntimeError('must never execute')\n")
            with self.assertRaisesRegex(ValueError, "source changed"):
                load_source_methods(path)

    def test_source_speed_observation_is_not_silently_repaired(self):
        env = make_source_probe()
        env.step([5, 5])
        departure = env.vessel_states[0]["current_speed"]
        env.step([3, 5])
        self.assertEqual(env.vessel_states[0]["chosen_speed_factor"], 0.5)
        self.assertEqual(env._get_obs()[7], departure)


if __name__ == "__main__":
    unittest.main()
