"""Inspect F1 evidence for locomotion in a KU-HAR recording."""

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from fuzzy.context import LowTerm
from fuzzy.features import locomotion_features
from har.data import read_windows


@dataclass(frozen=True)
class LocomotionEvidence:
    acceleration_rms: float
    rhythmicity: float
    period_seconds: float | None
    medium_acceleration: float
    high_rhythmicity: float
    short_period: float
    firing_strength: float


@dataclass(frozen=True)
class LocomotionRule:
    acceleration_limits: tuple[float, float, float, float]
    rhythm_limits: tuple[float, float]
    short_period: LowTerm

    def __post_init__(self):
        a, b, c, d = self.acceleration_limits
        if not (0 <= a < b < c < d and math.isfinite(d)):
            raise ValueError("medium acceleration needs four finite, increasing nonnegative limits")
        low, high = self.rhythm_limits
        if not 0 <= low < high <= 1:
            raise ValueError("high rhythmicity needs two increasing limits in [0, 1]")

    def evaluate(self, signal: np.ndarray) -> LocomotionEvidence:
        intensity, rhythm, period = locomotion_features(signal)
        medium = float(np.interp(intensity, self.acceleration_limits, (0, 1, 1, 0)))
        high = float(np.interp(rhythm, self.rhythm_limits, (0, 1)))
        short = 0.0 if period is None else self.short_period.membership(period)
        return LocomotionEvidence(intensity, rhythm, period, medium, high, short, medium * high * short)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--accel-medium", type=float, nargs=4, required=True,
                        metavar=("ZERO1", "FULL1", "FULL2", "ZERO2"), help="RMS limits in m/s²")
    parser.add_argument("--rhythm-high", type=float, nargs=2, required=True,
                        metavar=("ZERO", "FULL"), help="normalized autocorrelation limits")
    parser.add_argument("--period-short", type=float, nargs=2, required=True,
                        metavar=("FULL", "ZERO"), help="period limits in seconds")
    args = parser.parse_args()
    try:
        rule = LocomotionRule(tuple(args.accel_medium), tuple(args.rhythm_high), LowTerm(*args.period_short))
        for window in read_windows(args.csv):
            evidence = rule.evaluate(window.signal)
            print(json.dumps({"serial": window.serial, "label": window.label, **asdict(evidence)}))
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
