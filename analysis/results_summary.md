# Results summary

Aggregated over **kept** flights only (see audit list below for rejected flights).

## Tracking error by formation (mean +/- std across kept flights)

Instantaneous 3D tracking error over all `phase == RUN` samples of the kept flights. The formation manager republishes the target every control tick (dwell time ~= 0 s), so there is no meaningful settled/transient split.

| Formation | N flights | Median [m] | RMSE [m] | p95 [m] |
|---|---|---|---|---|
| square | 7 | 0.647 +/- 0.081 | 0.736 +/- 0.111 | 1.345 +/- 0.247 |
| circle | 7 | 0.189 +/- 0.011 | 0.239 +/- 0.047 | 0.383 +/- 0.172 |
| spiral | 6 | 0.238 +/- 0.150 | 0.558 +/- 0.075 | 1.218 +/- 0.291 |
| fire_search | 1 | 0.440 (N=1) | 0.487 (N=1) | 0.777 (N=1) |

## Representative flights used in figures F2-F5

| Formation | Source file |
|---|---|
| square | flight_log_20260604_145944.csv |
| circle | flight_log_20260604_145944.csv |
| spiral | flight_log_20260604_145944.csv |
| fire_search | flight_log_20260603_125104.csv |

Transition-cost figure (F7) built from 59 phase==TRANSITION events across all logs.

## Broken-flight rejection audit

Criteria: settled-median error > 1.0 m, OR >2% of RUN samples outside arena bounds (|x|>2.0 m, |y|>2.0 m, z<-0.3 m, z>2.5 m).

| Source file | Formation | N | Settled median [m] | OOB fraction | Decision | Reason |
|---|---|---|---|---|---|---|
| flight_log_20260603_120309.csv | circle | 318 | 0.193 | 0.0% | **KEPT** | ok |
| flight_log_20260603_124738.csv | circle | 243 | 0.198 | 16.5% | **DROPPED** | OOB fraction 16.5% > 2% |
| flight_log_20260603_125104.csv | circle | 797 | 0.182 | 0.0% | **KEPT** | ok |
| flight_log_20260603_132806.csv | circle | 214 | 0.440 | 0.0% | **KEPT** | ok |
| flight_log_20260603_151900.csv | circle | 288 | 0.637 | 0.0% | **KEPT** | ok |
| flight_log_20260604_114200.csv | circle | 159 | 0.190 | 0.0% | **KEPT** | ok |
| flight_log_20260604_114945.csv | circle | 107 | 0.202 | 0.0% | **KEPT** | ok |
| flight_log_20260604_145944.csv | circle | 872 | 0.174 | 0.0% | **KEPT** | ok |
| flight_log_20260603_125104.csv | fire_search | 1322 | 0.027 | 0.0% | **KEPT** | ok |
| flight_log_20260603_120309.csv | spiral | 1493 | 0.021 | 0.0% | **KEPT** | ok |
| flight_log_20260603_125104.csv | spiral | 2381 | 0.026 | 0.0% | **KEPT** | ok |
| flight_log_20260603_151900.csv | spiral | 1691 | 0.028 | 0.0% | **KEPT** | ok |
| flight_log_20260604_114200.csv | spiral | 1819 | 0.047 | 0.0% | **KEPT** | ok |
| flight_log_20260604_114945.csv | spiral | 1661 | 0.031 | 0.0% | **KEPT** | ok |
| flight_log_20260604_145944.csv | spiral | 8539 | 0.030 | 0.0% | **KEPT** | ok |
| flight_log_20260603_120309.csv | square | 262 | 0.049 | 0.0% | **KEPT** | ok |
| flight_log_20260603_124243.csv | square | 132 | 0.690 | 22.0% | **DROPPED** | OOB fraction 22.0% > 2% |
| flight_log_20260603_124738.csv | square | 301 | 0.077 | 23.9% | **DROPPED** | OOB fraction 23.9% > 2% |
| flight_log_20260603_125104.csv | square | 327 | 0.072 | 0.0% | **KEPT** | ok |
| flight_log_20260603_132806.csv | square | 372 | 0.041 | 0.0% | **KEPT** | ok |
| flight_log_20260604_104940.csv | square | 435 | 0.777 | 23.7% | **DROPPED** | OOB fraction 23.7% > 2% |
| flight_log_20260604_114200.csv | square | 485 | 0.042 | 0.0% | **KEPT** | ok |
| flight_log_20260604_114945.csv | square | 165 | 0.195 | 0.0% | **KEPT** | ok |
| flight_log_20260604_140104.csv | square | 115 | 0.407 | 0.0% | **KEPT** | ok |
| flight_log_20260604_145944.csv | square | 595 | 0.051 | 0.0% | **KEPT** | ok |
