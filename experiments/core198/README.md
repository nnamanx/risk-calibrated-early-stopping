# Core-198 early-stopping experiments

- `core198_rebuild_predictor.ipynb` rebuilds and calibrates the final-loss
  predictor and evaluates it on eight locked pools using recorded runs.
- `core198_live_policy.ipynb` verifies on a T4 that PRUNE stops at update
  256 and KEEP resumes from 256 to 512.

## Locked replay results

The primary policy and its no-pruning variant each recovered 8 of 8
winners and used 39,680 optimizer updates. The tested fixed-rung
Successive Halving baseline also recovered 8 of 8 and used 61,440
updates. The policy used 35.4% fewer replay updates than that baseline.
Enabling calibrated pruning saved zero additional updates in the
primary comparison.

## Reproduction inputs

The notebooks use the Core-198 manifest, training logs, and frozen
model in Google Drive. The live notebook also uses `thesis-pilot-01.zip`.
The reported locked replay and live policy checks load the frozen
artifacts from `rebuilt_artifacts/20261208T170649617020Z`.
The rebuild notebook also displays a later artifact export. Its final
prediction check reads the earlier T4 resume run at
`live_resume_checks/20261208T174133036061Z`.

The `results/` directory contains the replay tables, decision traces,
calibration rule, and both live policy check records.
