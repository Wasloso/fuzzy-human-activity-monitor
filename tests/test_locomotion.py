import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fuzzy.context import LowTerm
from fuzzy.features import locomotion_features
from fuzzy.locomotion import LocomotionRule


def periodic_window(period, cycles):
    moving = np.arange(period * cycles) % period < period // 2
    axes = np.zeros((6, moving.size))
    axes[1, moving] = 3
    axes[2, moving] = 4
    return axes


class LocomotionTests(unittest.TestCase):
    def test_detects_peaks_at_both_ends_of_the_search_range(self):
        for lag in (30, 200):
            with self.subTest(lag=lag):
                intensity, rhythm, period = locomotion_features(periodic_window(lag, 4))
                self.assertAlmostEqual(intensity, 5 / np.sqrt(2))
                self.assertAlmostEqual(rhythm, 0.75)
                self.assertEqual(period, lag / 100)

    def test_missing_peak_suppresses_rule(self):
        rule = LocomotionRule((0, 1, 5, 6), (0, 1), LowTerm(0.4, 0.6))
        ramp = np.zeros((6, 500))
        ramp[0] = np.linspace(1, 4, 500)
        gyro_only = np.roll(periodic_window(50, 10), 3, axis=0)
        for axes in (np.ones((6, 500)), periodic_window(40, 1), ramp, gyro_only):
            evidence = rule.evaluate(axes)
            self.assertIsNone(evidence.period_seconds)
            self.assertEqual(evidence.rhythmicity, 0)
            self.assertEqual(evidence.firing_strength, 0)

    def test_slow_rhythm_suppresses_locomotion_rule(self):
        rule = LocomotionRule((0, 1, 5, 6), (0, 0.5), LowTerm(0.4, 0.6))
        evidence = rule.evaluate(periodic_window(100, 8))
        self.assertEqual(evidence.medium_acceleration, 1)
        self.assertEqual(evidence.high_rhythmicity, 1)
        self.assertEqual(evidence.short_period, 0)
        self.assertEqual(evidence.firing_strength, 0)

    def test_csv_cli_reports_three_memberships_and_product(self):
        axes = periodic_window(50, 10)
        length = axes.shape[1]
        padded = np.pad(axes, ((0, 0), (0, 1500 - length)), constant_values=999)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "raw.csv"
            with path.open("w", newline="") as stream:
                csv.writer(stream).writerow([*padded.ravel(), 11, length, "009"])
            result = subprocess.run(
                [sys.executable, "-m", "fuzzy.locomotion", str(path),
                 "--accel-medium", "0", "5", "6", "7", "--rhythm-high", "0.8", "1",
                 "--period-short", "0.4", "0.6"],
                check=True, capture_output=True, text=True,
            )
        report = json.loads(result.stdout)
        self.assertEqual((report["serial"], report["label"]), ("009", 11))
        self.assertEqual(report["period_seconds"], 0.5)
        self.assertAlmostEqual(report["medium_acceleration"], 1 / np.sqrt(2))
        self.assertAlmostEqual(report["high_rhythmicity"], 0.5)
        self.assertAlmostEqual(report["short_period"], 0.5)
        self.assertAlmostEqual(report["firing_strength"], 0.25 / np.sqrt(2))
