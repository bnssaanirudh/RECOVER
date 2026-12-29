# RECOVER-MTS CPU extension — results and manuscript decisions
Date: 29 December 2026

## Verified evidence
- TEP archive: 33 internal hashes; 840 archived branches (720 main, 48 fine, 72 fine-positive). Recomputed score-based labels agree in all cases. Archived path validity not independently reconstructed.
- Four-tank: 864 anchors, 48 families, 15,552 clean branches, 41,472 feedback-corruption/clean-repeat branches, 576 MPC branches, 144 adaptive-solver branches; 57,744 executed simulation branches excluding timing-only runs. These are repeated scenario evaluations, not independent observations.
- Recovery labels independently checked against saved clean sampled traces; numerical comparator 144/144 witness and sampled path agreements, max sampled level error 0.000436783 cm.
- Rational fixtures: 108/108 known infeasible certified, 108/108 known feasible verified by primal corner; zero false certificates. Scope is exact linear models only.

## Primary held-out recovery-witness yield
Nine-candidate portfolio B=2; oracle sees all nine outcomes; MPC is a separate B=1 comparator. Each split/mode has 144 eligible anchors in eight families.

| split | persistent | dev_greedy | finite_pool_oracle | logistic | random_expected | MPC_(B=1) |
| --- | --- | --- | --- | --- | --- | --- |
| test_interpolation | 0 | 1.0000 | 1.0000 | 1.0000 | 0.9940 | 1.0000 |
| test_interpolation | 1 | 0.9792 | 1.0000 | 1.0000 | 0.8380 | 0.8542 |
| test_shift | 0 | 0.7778 | 0.8681 | 0.1667 | 0.6117 | 0.8542 |
| test_shift | 1 | 0.8264 | 0.8889 | 0.7917 | 0.3800 | 0.7639 |

## Inference
Family-cluster bootstrap, 5000 resamples, unadjusted descriptive intervals.

| split | persistent | budget | contrast | groups | difference | lo | hi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test_interpolation | 0 | 2 | logistic minus dev_greedy | 8 | 0.0000 | 0.0000 | 0.0000 |
| test_interpolation | 1 | 2 | logistic minus dev_greedy | 8 | 0.0208 | 0.0000 | 0.0486 |
| test_shift | 0 | 2 | logistic minus dev_greedy | 8 | -0.6111 | -0.7571 | -0.4028 |
| test_shift | 1 | 2 | logistic minus dev_greedy | 8 | -0.0347 | -0.0833 | 0.0069 |

## Key negative findings
- Shifted cleared regime: logistic is much worse than the dev-selected portfolio and random expected discovery. Strong model-informed control remains competitive; learning is not universally superior.
- Shifted persistent LQI_light recovery yield drops from 82.64% clean to 52.08% under 1 cm sensor noise, and 67.36% under combined 0.5 cm noise, 20% missing plus outage.
- Wide threshold/horizon dependence (for shifted persistent LQI_light, 9.72–100.00% across definitions) makes prespecification essential. Shorter recovery horizons still require 480 s sampled path validity.
- Calibration deteriorates under valve shift; see Brier/ECE tables. No guarantee.
- TEP runtime replay and full raw path validity still pending; TEP archive has only score traces and summaries. No new physical measurements.

## Paper decision
Reframe contribution as an auditable finite-budget recovery-witness assessment methodology and evidence on failure of transfer, not a new universally superior controller. Include distinct comparisons of interpolation and severe shift, model-informed baselines, uncertainty and denominator definitions. Avoid claims of physical validation, certified nonlinear reachability, or journal acceptance. Continuous gradient-free optimization not benchmarked here beyond random no-replacement finite-portfolio search; independent process-model validation remains to be addressed.
