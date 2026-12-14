# Threshold calibration and security monitor selection in digital twin replay of water networks

This repository provides a fully reproducible implementation of a paired replay study on the EPANET Net3 water distribution network. A digital twin replaces part of the telemetry stream, and the study measures how the choice of alarm thresholds changes which security monitor appears best under a false-alarm budget.

## What the code does

- Simulates 300 twelve-day blocks of Net3 with WNTR, with 1,800 constructed events from five attack families (pump manipulation, unauthorised withdrawal, tank-level spoofing, and withdrawal concealed by sensor replay).
- Replaces seven context pressures with the output of a hydraulic twin under four reconstruction methods and seven scenarios.
- Evaluates six frozen monitors (seasonal residual, PCA residual, Mahalanobis distance, isolation forest, autoregressive predictor, CUSUM) with thresholds calibrated either on the original record or on normal twin replay.
- Scores each selection on the reference record: selection regret, alarm-budget violations, abstention, split-conformal regret certificates, and block-level paired comparisons.

## Contents

| Path | Purpose |
|---|---|
| `Code/Twin_Replay.ipynb` | Executed notebook: selection rules and their consistency checks, the Net3 testbed, and the full analysis |
| `Code/results.json` | Summary of every reported quantity |
| `Code/block_outcomes.npz` | Missed events and normal alarm onsets for every block, reconstruction, scenario and monitor |
| `Code/paired_analysis.py` | Block-level calibration analysis (writes `paired_calibration.json`) |
| `Code/robustness.py` | Multiplicity-adjusted intervals, violation-severity and related sensitivity checks (writes `robustness.json`) |
| `Code/calibration_audit.py` | Cost sensitivity and break-even penalties (writes `calibration_costs.csv` and `Figures/calibration_cost.pdf`) |
| `Code/transfer_check.py` | Grid check of the ranking-transfer condition |
| `Code/workflow.py` | Workflow diagram (`Figures/workflow.pdf`) |
| `Figures/` | Figures used in the article |

## Reproducing the results

The analysis scripts need Python 3 with NumPy; `calibration_audit.py` and `workflow.py` also need ReportLab. Run them from the repository root, for example `python Code/paired_analysis.py`. They read the saved outcomes and reproduce the stored JSON and CSV files exactly.

To regenerate the outcomes themselves, open `Code/Twin_Replay.ipynb` with Python 3.10 or later (NumPy, pandas, scikit-learn, matplotlib; WNTR is installed by the first cell if missing) and run it from the top. The full study takes about half an hour on two CPU cores; setting `QUICK = True` runs a 30-block smoke test. Random seeds are fixed.

The final notebook section optionally reads BATADAL Training Dataset 1 (`BATADAL_dataset03.csv`, available from https://www.batadal.net/data.html) to check forecast timing and an identity control. It reads no BATADAL attack or test record.

## Scope

All results come from the simulated Net3 testbed with constructed attacks. They describe the behaviour of the selection rules, calibration domains and reconstruction methods under controlled twin error, not the performance of any operating utility.

## Citation

See `CITATION.cff`.

## Licence

MIT, see `LICENSE`.
