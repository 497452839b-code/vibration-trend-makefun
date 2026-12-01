# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

`main.py` (Python 3.13, standard library only) reads each `<id>.in` file —
one JSON line `{"timestamps": [...], "values": [...]}` — from the directory
named by `MAKEFUN_INPUT_DIR` (default `/input`) and writes the matching
`<id>.out` file — one JSON line `{"label": ..., "onset_time": ...}` — to
`MAKEFUN_OUTPUT_DIR` (default `/output`). The label is one of
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`; `onset_time` is a finite number for a change and
`null` otherwise.

## Method

1. **Inactive (floor) separation** — split readings at the largest gap in
   log-value space; sustained low stretches are inactive periods, isolated
   low readings are glitches. Apply insufficient-data rules A (<15 active
   readings) and B (active span <14 days).
2. **Glitch removal** — Hampel-style filter against neighboring medians.
3. **Rule C** — a clear upward departure confined to the last 2–5 active
   readings inside the 7-day window (with no earlier sustained elevation)
   is `insufficient_data`.
4. **Change search** — bin the working readings into upper/lower level
   tracks (per-bin 75th/25th percentiles, robust to bimodal operating
   levels) and search each track for a single upward departure:
   piecewise-constant (step), continuous log-linear / value-linear /
   quadratic rises, a three-segment model, and an excursion detector
   (spike with recovery), all under the confirmed-change constraints
   (≥6 readings spanning ≥10 days before onset, ≥7 spanning ≥14 days
   after).
5. **Verification** — candidates must clear robust segment-median tests
   on the track (departure > ~15% and above the noise gate, recovery
   fraction for spikes, monotone thirds and a jump test for rises, a
   whole-distribution quantile-shift test against operating-level
   mix-ratio changes, and a pre-segment reach test against cycles).
   Qualified spikes take precedence; otherwise the largest departure wins.
6. **Onset refinement** — steps/spikes: L2 split on raw readings around
   the coarse onset. Rises: continuous two-segment linear kink fit on
   the track in a window around the 10%-crossing.

The program is deterministic (no randomness, no clock dependence) and
runs in well under the per-case time cap even for 30,000-reading inputs.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## License

MIT — see `LICENSE`.
