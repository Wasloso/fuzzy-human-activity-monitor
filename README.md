# Fuzzy human activity monitor

The first implemented part of the CNN and fuzzy activity monitor reads the
headerless KU-HAR raw-samples CSV used by the S1 project. Inspect a local copy
with Python 3.13+ and uv:

```sh
uv run kuhar-inspect /path/to/KU-HAR_v1.0_raw_samples.csv
```

The JSON report includes the SHA-256 digest, window count, counts for class
IDs 0–17, and the shortest and longest recorded lengths in samples.

`har.data.read_windows(path)` takes a `pathlib.Path` and yields one window at
a time in file order. Each window contains an unscaled float32 array shaped
`(6, length)`, the original class ID, and the subsample serial. The reader
uses the recorded length to discard padding from each of the six 1500-sample
axis blocks. The serial identifies the subsample. Subject identity requires
separate provenance.

## Inspect the F1 rest rule

The first F1 rule measures how strongly a recording matches **low acceleration
AND low rotation**. It computes the RMS of each three-axis vector magnitude on
the recorded samples. Each low membership is 1 through its first limit, falls
linearly to 0 at its second limit, and stays 0 above that. Multiplying the two
memberships gives the rule's firing strength.

This example uses illustrative limits in m/s² and rad/s. Choose limits using
training data before evaluating a held-out recording.

```sh
uv run python -m fuzzy.context data/KU-HAR_v1.0_raw_samples.csv --accel-low 0.1 0.5 --gyro-low 0.02 0.10
```

Each JSON line reports the subsample serial, dataset label, both RMS values,
both memberships, and their product. A firing strength of 0.25, for example,
can arise when both memberships are 0.5. Group inference and CNN score
correction are later stages.

## Inspect the F1 locomotion rule

The second F1 rule multiplies the memberships for **medium acceleration,
high rhythmicity, and short period**. It finds the strongest positive local
peak in the autocorrelation of the mean-centered acceleration magnitude,
normalized by the zero-lag value. At 100 Hz it searches lags from 0.3 to
2 seconds and requires enough recorded samples for two candidate periods.
If there is no qualifying peak, the JSON output gives a null period and zero
firing strength.

The example supplies illustrative breakpoints for the trapezoidal medium
term (m/s²), the rising high term (unitless), and the falling short term
(seconds). Select these on training data before evaluating performance.

```sh
uv run python -m fuzzy.locomotion data/KU-HAR_v1.0_raw_samples.csv \
  --accel-medium 0.5 1 3 5 --rhythm-high 0.3 0.8 --period-short 0.5 1.0
```
