"""Read the channel-major KU-HAR raw-samples CSV used in the S1 project."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np


CHANNELS = 6
MAX_LENGTH = 1500
CLASS_COUNT = 18
SIGNAL_COLUMNS = CHANNELS * MAX_LENGTH


@dataclass(frozen=True)
class Window:
    signal: np.ndarray  # (6, valid time steps), accelerometer XYZ then gyro XYZ
    label: int
    serial: str  # Subsample identifier as written in the CSV


def _integer_field(value: str, name: str, low: int, high: int) -> int:
    number = float(value)
    if not number.is_integer() or not low <= number <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}], got {value!r}")
    return int(number)


def read_windows(path: Path) -> Iterator[Window]:
    """Yield unscaled windows in file order. Padding is excluded on every axis."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        for row in reader:
            try:
                if len(row) != SIGNAL_COLUMNS + 3:
                    raise ValueError(f"expected {SIGNAL_COLUMNS + 3} columns, got {len(row)}")
                label = _integer_field(row[-3], "label", 0, CLASS_COUNT - 1)
                length = _integer_field(row[-2], "length", 1, MAX_LENGTH)
                serial = row[-1].strip()
                if not serial:
                    raise ValueError("missing subsample serial")
                signal = np.array(
                    [row[start:start + length] for start in range(0, SIGNAL_COLUMNS, MAX_LENGTH)],
                    dtype=np.float32,
                )
                if not np.isfinite(signal).all():
                    raise ValueError("non-finite sensor value within the recorded length")
            except ValueError as exc:
                raise ValueError(f"{path}, row {reader.line_num}: {exc}") from exc
            yield Window(signal, label, serial)


def inspect_dataset(path: Path) -> dict:
    """Summarize the observed records and identify the input file by its bytes."""
    class_counts = Counter()
    length_counts = Counter()
    for window in read_windows(path):
        class_counts[window.label] += 1
        length_counts[window.signal.shape[1]] += 1
    if not length_counts:
        raise ValueError(f"{path} contains no windows")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "filename": path.name,
        "sha256": digest,
        "windows": length_counts.total(),
        "class_counts": {label: class_counts[label] for label in range(CLASS_COUNT)},
        "min_length": min(length_counts),
        "max_length": max(length_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a KU-HAR raw-samples CSV.")
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    try:
        report = inspect_dataset(args.csv)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
