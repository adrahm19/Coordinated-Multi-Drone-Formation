# Flight-log analysis pipeline

Reproducible analysis of the real 4-drone (cf10-cf13) Crazyswarm2/Lighthouse
formation-flight logs in `ros2_ws/flight_logs/*.csv`, producing the RMSE tables
and figures used in the paper.

## How to run

```bash
python3 compute_metrics.py
```

Run from inside `analysis/` (or anywhere — paths are resolved relative to the
script's own location, not the current working directory). It reads every CSV
in `../ros2_ws/flight_logs/`, prints a full audit log to stdout, and (re)writes:

- `results_summary.csv`
- `results_summary.md`
- `figures/*.png` and `figures/*.pdf` (300 DPI)

Re-running is idempotent — it always recomputes from the raw CSVs and
overwrites its own outputs. It does not read or modify anything outside
`analysis/`.

### Dependencies

Pure Python 3, with:

```
pandas
numpy
matplotlib
```

No ROS, no seaborn. Tested with pandas 2.1 / numpy 1.26 / matplotlib 3.6 (any
reasonably recent versions of the three should work). **Note:** on this
machine the default `python3` resolves to a virtualenv (`venv-ardupilot`) whose
matplotlib install cannot register the 3D projection (`Axes3D`) because of a
conflicting system/pip matplotlib install — figure F4 (3D spiral) will fail
silently or raise there. Use a clean interpreter, e.g. `/usr/bin/python3`, or
a fresh venv with `pip install pandas numpy matplotlib`.

## Method summary

- **Position error** = 3D Euclidean distance between `(actual_x,y,z)` and
  `(target_x,y,z)`, computed only where both are present.
- **Settled vs. transient**: `target_age_sec` is not used (it resets on every
  ~5 Hz republish). Instead, per `(source_file, drone, target_mode)` sorted by
  `log_time_sec`, we detect when the target position actually changes
  (rounded to ~1 mm) and track `dwell_time` = seconds since that change. A
  sample is `transient` if `dwell_time < move_duration`, else `settled`. For
  `circle` the target moves continuously (`move_duration = 0.25 s`), so median
  dwell time is ~0 s and almost every sample is `transient` by construction —
  this is reported as continuous tracking error, not steady-state convergence
  (see the note on F1/F6 and in `results_summary.md`).
- **RMSE** is restricted to `phase == RUN`.
- **Broken-flight rejection** (thresholds are named constants at the top of
  `compute_metrics.py`): a `(source_file, target_mode)` segment is dropped if
  its settled-median error exceeds 1.0 m, or if more than 2% of its RUN
  samples have an actual position outside the arena bounds
  (`|x|>2.0 m, |y|>2.0 m, z<-0.3 m, z>2.5 m`). Every segment's decision and
  numbers are printed to stdout and listed in `results_summary.md` — nothing
  is silently discarded.
- **Representative flights** for figures F2-F5 are chosen deterministically as
  the longest *kept* flight for that formation (by RUN-phase duration); the
  chosen file is printed and recorded in `results_summary.md`.

## Outputs

- `compute_metrics.py` — the full pipeline.
- `results_summary.csv` — per `(source_file, target_mode, drone)` metrics
  (`drone == "ALL"` rows are the per-flight, per-formation aggregate), plus
  `kept`/`drop_reason` columns from the rejection audit.
- `results_summary.md` — the paper-ready aggregated RMSE table (mean ± std
  across kept flights, settled vs. transient, per formation) and the full
  kept/dropped audit list.
- `figures/` — see mapping below.

## Figures → paper claims

| File | Claim it supports |
|---|---|
| `f1_rmse_by_formation` | Headline tracking-accuracy result: settled vs. transient RMSE per formation, aggregated over all kept flights with across-flight variability (error bars). |
| `f2_convergence` | The controller converges after each waypoint change — per-drone error drops back down following each target update, shown for a representative flight of each formation. |
| `f3_trajectory_xy_{square,circle,spiral}` | The swarm actually flies the commanded formation shape — actual XY paths overlaid on the commanded waypoints, one figure per formation. |
| `f4_trajectory_3d_spiral` | Showcase figure: the spiral formation's helical (up/down) structure in 3D. |
| `f5_interdrone_safety` | The inter-drone collision constraint (0.15 m floor) was respected throughout a representative multi-drone flight — minimum pairwise distance over time and the full pairwise-distance distribution. |
| `f6_error_distribution` | No single drone has systematically degraded tracking — per-drone settled-error boxplots per formation. |
| `f7_transition_cost` | Quantifies the cost (duration, error) of switching between formations, isolated to `phase == TRANSITION` samples across all logs. |

## Known data caveats (see stdout / results_summary.md for specifics)

- 3 of 14 files in `flight_logs/` are empty (header-only) and are skipped.
- 4 of 25 `(source_file, target_mode)` segments are dropped by the rejection
  filter — all are `square` or `circle` segments from flights with clear
  tracking loss (settled-median error and/or out-of-bounds fraction far above
  threshold). See the audit table for exact numbers.
- `fire_search` appears in only one flight in the whole dataset, so it has no
  across-flight std and no dedicated F2/F3 panel (aggregate figures F1/F6
  still include it).
- No communication-latency data exists in these logs and none is inferred or
  fabricated here.
