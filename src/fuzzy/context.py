"""Inspect the first F1 antecedent: low intensity AND low rotation."""

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from fuzzy.features import motion_rms
from har.data import read_windows


@dataclass(frozen=True)
class LowTerm:
    """Left shoulder with full membership through full and zero from zero."""

    full: float
    zero: float

    def __post_init__(self):
        if not (0 <= self.full < self.zero and math.isfinite(self.zero)):
            raise ValueError("low-term limits must be finite and satisfy 0 <= FULL < ZERO")

    def membership(self, value: float) -> float:
        if value <= self.full:
            return 1.0
        if value >= self.zero:
            return 0.0
        return (self.zero - value) / (self.zero - self.full)


@dataclass(frozen=True)
class RestEvidence:
    acceleration_rms: float
    rotation_rms: float
    low_acceleration: float
    low_rotation: float
    firing_strength: float


def evaluate_rest_rule(signal: np.ndarray, acceleration: LowTerm, rotation: LowTerm) -> RestEvidence:
    intensity, angular_speed = motion_rms(signal)
    low_i = acceleration.membership(intensity)
    low_w = rotation.membership(angular_speed)
    return RestEvidence(intensity, angular_speed, low_i, low_w, low_i * low_w)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--accel-low", type=float, nargs=2, metavar=("FULL", "ZERO"),
                        required=True, help="acceleration RMS limits in m/s²")
    parser.add_argument("--gyro-low", type=float, nargs=2, metavar=("FULL", "ZERO"),
                        required=True, help="rotation RMS limits in rad/s")
    args = parser.parse_args()
    try:
        acceleration = LowTerm(*args.accel_low)
        rotation = LowTerm(*args.gyro_low)
        for window in read_windows(args.csv):
            evidence = evaluate_rest_rule(window.signal, acceleration, rotation)
            print(json.dumps({"serial": window.serial, "label": window.label, **asdict(evidence)}))
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
