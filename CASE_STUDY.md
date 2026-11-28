# A bounded forecasting experiment

## Question and decision

A small operator wants to know whether a low-infrastructure weather signal can anticipate tomorrow’s high better than “same as today.” This project tests that narrow proposition with public station records and an externally reproducible evaluation. It does not claim to compete with a weather service, solve forecast deployment, or represent a historical stream of true as-issued observations.

**Decision:** keep the simpler random-search SVR as a candidate for future work, and carry persistence along as a fallback and a monitoring comparator. Do not invest further in the learned tree guide without stronger evidence or a materially more expensive search problem.

## From archive to feature table

1. Decode the NOAA fixed-width file, record data flags, reject nonblank quality flags and missing values, and expand to all **7,670 calendar days** in 2005–2025. After cleaning, there are 7,312 TMAX and 7,209 TMIN values.
2. Form a 1-day lead *after* reindexing. A missing January 2 is a missing target on January 1, never a substitute January 3 forecast. No interpolation, backward fill, or use of future observed weather.
3. At issue date `t`, use highs at `t, t−1, t−2`, lows at `t, t−1`, the day-`t` range, and sine/cosine of the known target calendar phase. Standardize features inside each fit from the then-eligible training rows only. The seasonal baseline is the median high by the **target** month from those same training rows.
4. Keep a truly shared scoring frame: every reported model, including the two baselines, predicts exactly the same valid targets. Four test days lack sufficient eligible input or labels. This complete-case comparison is fair among methods but does not measure the superior coverage a baseline might have outside that frame.

## Evaluation protocol

| Validation target year | Prior train era | Train rows | Validation rows |
| --- | --- | ---: | ---: |
| 2020 | 2014–2019 | 2,181 | 336 |
| 2021 | 2015–2020 | 2,154 | 275 |
| 2022 | 2016–2021 | 2,068 | 365 |
| Final test 2023–2025 | Fit once on 2017–2022 | 2,071 | 1,092 / 1,096 |

A candidate’s objective is pooled absolute error over the three forward validation years. No 2023–2025 target is used to tune models, fit scaler, train guide, or choose the representative seed. No test-period refit: fixed parameters and coefficients, changing day-`t` inputs. For each method, report the seed-11 best validation candidate on the final test; seeds 37 and 83 show search variation without selecting on test results.

### Search ablation

- 64 prespecified combinations: RBF SVR `C ∈ {1,4,16,64}`, `gamma ∈ {scale,0.025,0.1,0.4}`, `epsilon ∈ {0.05,0.2,0.5,1}` (°C).
- Eight distinct evaluations per method per seed; three chronological fits per candidate, so 24 fits per run. The first three candidates are common within each seed. Duplicate candidates do not spend budget and no arm uses a warmed cross-arm evaluation cache.
- **Random:** uniform choice among untested candidates.
- **MCTS:** ordered C→gamma→epsilon tree, uniform rollout after first unexpanded node; reward is negative validation MAE; child mean plus exploration bonus weighted 0.14; backpropagate trial score along the prefix.
- **Guided MCTS:** same budget and tree order; a ridge predictor trained on already-paid one-hot trial observations estimates scores for untested leaves, guides child selection and rollout. Mix 42% learned branch estimate with 58% observed branch mean (global observed mean as an unvisited fallback). Guidance has CPU overhead but does not purchase extra SVR evaluations. It is a small experimental heuristic, and not a claim about any proprietary system.

| Search method | Median best validation MAE (3 seeds) | Median search time, seconds | Seed-11 finalist C / gamma / epsilon |
| --- | ---: | ---: | --- |
| Random | 2.255 | 3.66 | 64 / 0.025 / 0.2 |
| MCTS | 2.295 | 3.87 | 4 / 0.1 / 0.05 |
| Guided MCTS | 2.295 | 3.68 | 4 / 0.1 / 0.05 |

This is too small a comparison for general ranking. Identical seed-11 finalists make the two tree arms tie on the final test, not equivalence across seeds. Eight evaluations and three seeds may favor broad coverage more than a useful structure could help. More expensive spaces and many paired seeds would be needed to judge sample-efficiency. Recorded times are a single managed CPU environment and are descriptive; do not interpret slight wall-clock differences as causal overhead measurements. Final fit times ranged 0.10–0.12 seconds; predicting all test rows took 0.05 seconds per SVR model in this run.

## Error and uncertainty

![Time-series trace and error regime comparison](results/error-regimes.png)

- Overall, random-search SVR is 0.204°C better by MAE than persistence. Paired 2,000-resample moving-block bootstrap (14 consecutive days, no jumps over missing dates, common dates paired) estimates a **95% interval of [−0.305, −0.063]°C** for random minus persistence MAE. It reflects variability of the holdout difference, not a tomorrow prediction interval and not uncertainty over SVR tuning. The stationary-block approximation does not remove potential temporal/seasonal distribution shifts.
- Hot targets (≥35°C, 293 days): persistence 1.008°C, random-search SVR 1.220°C. Stable targets (absolute day-to-day change <2°C, 614 days): persistence 0.777°C, SVR 1.289°C. Persistence is genuinely difficult to beat when conditions change slowly.
- Rapid cooling (target − issue high ≤ −5°C, 102 days): persistence 7.955°C, SVR 6.165°C, and even basic seasonal median 5.234°C. This does **not** establish a deployable switch: the regimes are defined by the observed future target and are only for retrospective diagnosis.
- Positive bias is overprediction. Random-search SVR +0.069°C and persistence −0.021°C are aggregate summaries and can conceal offsetting biases. High error quantiles and the cooling subset make that distinction operationally important.

## Boundaries and a credible next step

Today's final high/low and subsequent archive revisions need not be available when a real forecast would be issued. A historically valid deployment would set a precise local issue clock, use as-of data and time-of-observation metadata, model inputs missing at that clock, compare against NOAA/NWS forecasts of equivalent lead, and monitor the availability of both observations and predictions. Station changes, sparse missingness, and extrapolation to another location were not studied. The sample uses one station and an archive retrieved after the evaluation period. The most useful next experiment is a separately frozen prospective validation with those availability checks and a larger independent set of weather stations, rather than fitting this holdout again.

## File-level audit

`hindcast.py` handles parsing through scoring and saves one fitted estimator per search arm; `test_hindcast.py` checks flag cleaning, adjacency, feature causality, evaluation accounting, chronological order, and paired interval behavior; `plot_results.py` renders directly from generated CSV/JSON; `results/` contains date-level predictions, search trace, measurement/source/quality counts, timing and exact estimates. No portfolio or public posting is part of the analysis run.
