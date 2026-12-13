import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fuzzy.context import LowTerm, evaluate_rest_rule
from fuzzy.features import motion_rms


class RestRuleTests(unittest.TestCase):
    def test_rms_uses_all_axes_and_actual_duration(self):
        axes = np.array([[3, 0], [4, 0], [0, 0], [0, 0], [0, 0], [0, 2]])
        np.testing.assert_allclose(motion_rms(axes), np.sqrt([25 / 2, 4 / 2]))

    def test_one_active_sensor_can_suppress_the_rest_rule(self):
        term = LowTerm(1, 3)
        axes = np.zeros((6, 1))
        for accel, gyro, expected in [(0, 0, 1), (1, 1, 1), (2, 2, 0.25),
                                      (3, 0, 0), (0, 4, 0)]:
            with self.subTest(accel=accel, gyro=gyro):
                axes[0, 0], axes[5, 0] = accel, gyro
                self.assertEqual(evaluate_rest_rule(axes, term, term).firing_strength, expected)

    def test_invalid_breakpoints_and_windows(self):
        for limits in [(0, 0), (2, 1), (-1, 1), (0, np.inf), (np.nan, 1)]:
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                LowTerm(*limits)
        for axes in [np.zeros((6, 0)), np.zeros((1, 6)), np.full((6, 1), np.nan)]:
            with self.assertRaises(ValueError):
                motion_rms(axes)

    def test_cli_explains_firing_on_recorded_samples_only(self):
        axes = [[v] + [900] * 1499 for v in [3, 4, 0, 0, 0, 1]]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "raw.csv"
            with path.open("w", newline="") as stream:
                csv.writer(stream).writerow([v for axis in axes for v in axis] + [11, 1, "001"])
            result = subprocess.run(
                [sys.executable, "-m", "fuzzy.context", str(path),
                 "--accel-low", "4", "6", "--gyro-low", "0", "4"],
                check=True, capture_output=True, text=True,
            )
        self.assertEqual(json.loads(result.stdout), {
            "serial": "001", "label": 11, "acceleration_rms": 5, "rotation_rms": 1,
            "low_acceleration": 0.5, "low_rotation": 0.75, "firing_strength": 0.375,
        })
