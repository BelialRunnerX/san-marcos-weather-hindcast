# San Marcos, one day ahead
### A station-only hindcast and a fair-budget search benchmark

Could recent local weather observations, without a numerical weather model, beat simply carrying today’s high forward? On **1,092 common test dates in 2023–2025**, the random-search-tuned support-vector regressor cut mean absolute error by **0.204°C (8.0%)** relative to persistence. Equal-budget tree search and learned guidance did not improve on random search. This is archival research, not a live forecast.

![Validation search curves and held-out forecast errors](results/summary.png)

| Model | Test MAE °C | RMSE °C | Bias °C | 90th-percentile absolute error °C |
| --- | ---: | ---: | ---: | ---: |
| Persistence: day-t high | 2.538 | 3.718 | −0.021 | 6.100 |
| Train-only monthly median | 3.594 | 4.628 | −0.493 | 7.200 |
| RBF SVR, random search | **2.334** | **3.255** | +0.069 | **5.512** |
| RBF SVR, MCTS | 2.391 | 3.326 | +0.102 | 5.719 |
| RBF SVR, guided MCTS | 2.391 | 3.326 | +0.102 | 5.719 |

## Build and run

Tested on Python 3.12.14 with the pinned versions in `requirements.txt`. The repository includes the compressed original station input, fitted artifacts and generated outputs, so analysis can be reproduced without fetching changing NOAA data after dependencies are installed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
gzip -dc data/USC00417983.dly.gz > data/USC00417983.dly
sha256sum data/USC00417983.dly
python -m unittest -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python hindcast.py train
python plot_results.py
python hindcast.py predict --issue-date 2025-12-18 --model results/random.joblib
```

Uncompressed SHA-256: `da22e6f2212454790a4f21a1b78113274e69f4c6f25943a7e998ca218b5829f3`. The prediction command returns **25.265°C / 77.478°F** for the archived 2025-12-19 target. Other usable issue dates must have a target after training and no later than the fixed archival cutoff. Missing required inputs are rejected. Only load joblib files you trust: deserializing untrusted ones can execute code. The pinned model files are convenient reproducibility artifacts, not a serialization interoperability guarantee.

See [case study](CASE_STUDY.md) for experimental decisions, uncertainty, error regimes and limits; [provenance](data/PROVENANCE.md) for NOAA source and flags; and [results](results/) for holdout predictions, candidate traces, timings and model artifacts.
