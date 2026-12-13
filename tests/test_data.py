import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from har.data import inspect_dataset, read_windows


class DatasetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "raw.csv"
        # A distinct prefix per axis exposes both layout and padding mistakes.
        self.fields = [
            value
            for axis in range(6)
            for value in [axis, axis + 0.5] + [99] * 1498
        ]

    def write_rows(self, *metadata):
        with self.path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            for fields in metadata:
                writer.writerow(self.fields + list(fields))

    def test_reads_real_samples_in_axis_order(self):
        self.write_rows((0, "2.0", "001"))
        window, = read_windows(self.path)
        np.testing.assert_array_equal(
            window.signal, [[i, i + 0.5] for i in range(6)]
        )
        self.assertEqual(window.signal.dtype, np.float32)
        self.assertEqual((window.label, window.serial), (0, "001"))

    def test_inspection_reports_file_identity_counts_and_lengths(self):
        self.write_rows((17, 1500, 1), (17, 1, 2), (0, 2, 3))
        report = inspect_dataset(self.path)
        self.assertEqual(report["sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(report["windows"], 3)
        self.assertEqual((report["min_length"], report["max_length"]), (1, 1500))
        self.assertEqual(report["class_counts"][17], 2)
        self.assertEqual(report["class_counts"][0], 1)
        self.assertEqual(report["class_counts"][1], 0)

    def test_invalid_records_identify_the_row(self):
        for invalid in [(18, 2, 1), (0, 0, 1), (0, 1501, 1), (0, 1.5, 1), (0, 2)]:
            with self.subTest(invalid=invalid):
                self.write_rows((0, 2, 1), invalid)
                with self.assertRaisesRegex(ValueError, "row 2"):
                    list(read_windows(self.path))

    def test_nonfinite_values_only_matter_inside_the_recording(self):
        self.fields[1] = "nan"
        self.write_rows((0, 1, 1), (0, 2, 2))
        windows = read_windows(self.path)
        self.addCleanup(windows.close)
        self.assertEqual(next(windows).signal.shape, (6, 1))
        with self.assertRaisesRegex(ValueError, "row 2.*non-finite"):
            next(windows)
