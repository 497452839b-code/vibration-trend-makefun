# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

`main.py` (Python 3.13, standard library only) reads each `<id>.in` file — one JSON line `{"timestamps": [...], "values": [...]}` — from `MAKEFUN_INPUT_DIR` (default `/input`) and writes the matching `<id>.out` — one JSON line `{"label": ..., "onset_time": ...}` — to `MAKEFUN_OUTPUT_DIR` (default `/output`). Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`.

Method: log-space inactive-floor separation, Hampel despiking, insufficient-data rules A/B/C, upper/lower level-track binning, per-track change-point search (step / sustained-rise / spike models) with candidate validation, shape-aware onset refinement, plus a raw-reading spike detection path. Deterministic, no network, no randomness.
