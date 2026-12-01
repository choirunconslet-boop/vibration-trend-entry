# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/choirunconslet-boop/vibration-trend-entry/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/choirunconslet-boop/vibration-trend-entry/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A Python (stdlib only) classifier for the make.fun bounty
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).
Given one JSON line `{"timestamps": [...], "values": [...]}` it writes one
JSON line `{"label": ..., "onset_time": ...}` with one of
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

## Method (all in log space)

1. **Floor split** — inactive floor readings are removed by scanning the
   sorted values for the largest log-gap; a split only fires when the low
   group is far below the high group *and* reappears after active
   readings, so a step to a higher plateau is never mistaken for floor.
2. **Deglitch** — a reading deviating >0.7 log from the median of its ±3
   neighbours is dropped when the neighbours agree.
3. **Rules A/B** — fewer than 15 active readings or under 14 days of
   active span → `insufficient_data`.
4. **Level curve** — a ±5-day windowed median; baseline is the 75th
   percentile of the curve over the first quarter of the span, end level
   the median over the last fifth.
5. **Spike first** — a run of lightly-smoothed readings above baseline
   that peaks (>0.30 log) and recovers to baseline → `spike_recovery`,
   with confirmation gates on the pre/post groups.
6. **Persistent change** — end well above baseline and near the peak:
   step vs rise by a log-linear fit over the post-onset series; the onset
   is the last time the level sat at baseline before the final departure
   (midpoint crossing), refined by a slope-ratio-weighted fit back to
   baseline for slow rises. A change is confirmed only when at least 7
   readings spanning at least 14 days follow the midpoint crossing.
7. **Rule C** — a departure only in the last few readings (found by
   scanning back from the tail peak) → `insufficient_data`; else
   `no_change`.

## Verification

- All 8 public dev examples pass with the kit's official reference
  checker.
- 147/151 synthetic cases pass (3 seeds, 31 + 60 + 60 cases covering all
  five labels, generated to mirror the dev examples: cycles, noise,
  floor stretches, glitches, dense spike sampling).
- A 30,000-reading step case runs in ~0.35 s (cap is 1.2 s per case).
- Edge cases (4 readings, identical values, 1e-6 values, 1e6 values,
  all-floor) run without error and produce valid output.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```
