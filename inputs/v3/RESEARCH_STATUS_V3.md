# RECOVER-MTS V3 — branchable simulator, witness atlas and generalization audit
28 December 2026 | Exploratory research; not a deployment model or submission-ready manuscript.

## What changed since V2
1. New simulator-specific `src/recover_mts/sim/tep_branch.py`: TEP Studio 0.1.1 process snapshot plus deep-copied Ricker feedback controller, measurement and last implemented action. Closed-loop replay is exact in tested short branches. The old generic TEPBackend stub remains legacy; do not run legacy notebooks as V3 evidence.
2. Executed a modified Tennessee Eastman simulation benchmark, two time-resolution panels, nominal-band calibration and independent nominal coverage check.
3. Constructed a conditional recovery-witness atlas and five mining baselines with seed-only, fault-only and joint seed/fault exclusion.
4. Implemented an independent exact-rational bounded-linear infeasibility checker. Two unit tests exercise feasible and infeasible fixtures and reject an invalid multiplier. This is not yet connected to a TEP or learned-model relaxation; no TEP obstruction is proven.
5. Seven unit tests pass. No real chemical-process measurements or equipment were used.

## Protocol
Simulator: TEP Studio 0.1.1, modified temexd model, mode 1, documented Ricker-style controller (not independently validated against original implementation). Main time step 0.005 h, faster than reference 0.0005 h. Six independent nominal calibration seeds each run 3 simulated hours, using 0.05 h nonoverlapping means after warmup; six selected published measurements (pressure, temperature, three inventory levels and separator temperature). Use median center, 1.4826 times median absolute deviation (floor 1e-6), maximum standardized absolute deviation, calibration 99.5th percentile as the operating-band threshold. This nominal band is an empirical research proxy, NOT a process engineering specification, formal safety region, chance guarantee, or full quality/productivity condition. Main nominal panel: 399/400 blocks within calibrated band on eight separate evaluation seeds (correlated blocks; descriptive only).

Main: 8 seeds × 5 disturbance IDs × 3 durations = 120 anchors. Warmup 0.5 h before faults, duration 0.25, 0.75, 1.5 h. All anchors pass sampled pre-branch validity. 58 anchors are outside the band based on last full block. Others are not recovery attempts and are excluded from witness-rate denominator. Each anchor yields 2 disturbance continuation modes (externally cleared versus persistent) × 3 controller policies (continuing feedback; restart of controller state; repeatedly holding most recent implemented action), for 720 branches. Hold is deliberately a feedback-free negative control, not an operational recommendation. Controller restart is an experimental comparator, not a recommended intervention.

Branch horizon 1 h. Require finite measurements and action, no reported shutdown, nonnegative sampled simulator constraint margins and implemented actuator values in [0,100] at every sampled step, plus all five block means *after* 0.75 h in the nominal band. This is sampled validity and a blockwise dwell proxy, not proof of continuous-time safety or recovery by the exact deadline. No separate independent slew-rate rule or product-quality target implemented in this TEP pilot. The branch starts from the restored simulator and controller state; RNG continuation is shared at anchor. No independent replicate noise for every policy. Post-anchor fault clearing is exogenous, not a controller action.

## Main results
Among the 58 common out-of-band anchors:

| Policy | Fault cleared witnesses | Persistent fault witnesses | Valid sampled paths (out of 120 each mode) |
|---|---:|---:|---:|
| Continue feedback | 19/58 | 13/58 | 120 / 120 |
| Restart feedback | 21/58 | 8/58 | 120 / 120 |
| Hold prior action | 0/58 | 0/58 | 20 / 34 |

Any witness in tested library: 23/58 (39.7%) cleared and 13/58 (22.4%) persistent. Remaining 35 and 45 respectively are unresolved under tested policies, not proven unreachable. The library is tiny and includes no optimized intervention. Cases already in-band should be treated separately from cases lacking a witness. See full summary and anchor tables, branch scores, nominal coverage, atlas and figures in evidence/tep_v3. Main branch time approximately 89 s in this execution environment; no GPU.

## Resolution sensitivity
First panel: fixed 2 seeds, 2 faults, 2 durations, 8 anchors, 48 branches at reference dt=0.0005. Matched with corresponding coarse branches: zero witness disagreements and 3 sampled-validity disagreements; neither resolution finds a witness in that panel.
Second panel: outcome-informed follow-up to include promising conditions, NOT independent confirmatory test. Two seeds, 3 faults, 2 durations, 12 anchors, 72 branches at reference dt. Matched coarse/fine: 17 versus 18 branch witnesses, 3 branch witness disagreements, 1 anchor band-status disagreement, 6 sampled-validity disagreements. Fine calibration was rerun with independent nominal seeds at that time resolution; comparisons therefore reflect both numerical/resolution changes and recalibration. Do not infer equivalence. Across all runs 840 branch evaluations; fine panels repeat conditions and are not additional independent anchors.

## Mining target and initial findings
For out-of-band anchors, label whether at least one of the three tested policies has a witness under specified fault-persistence mode. All historical features from the pre-anchor window only: 41 measured channels (last, mean, SD, change), 12 implemented actions (last, mean). 188 features; fault and duration are not model features except condition lookup. Training excludes held-out seed, fault, or BOTH as indicated. No model calibration/tuning uses held-out rows. This is pilot OOF discrimination, not externally validated predictive performance. Policy library availability is the label, not intrinsic recoverability.

| Split | Mode | Condition lookup AUROC | History logistic AUROC | History RF AUROC |
|---|---|---:|---:|---:|
| Leave one seed out | cleared | 1.000 | 1.000 | 1.000 |
| Leave one seed out | persistent | 0.983 | 0.988 | 0.971 |
| Leave one fault out | cleared | 0.055 | 0.814 | 0.683 |
| Leave one fault out | persistent | 0.009 | 0.470 | 0.629 |
| Joint seed/fault exclusion | cleared | 0.057 | 0.825 | 0.683 |
| Joint seed/fault exclusion | persistent | 0.008 | 0.485 | 0.600 |

Condition lookup uses known fault and duration; if absent from training falls back to prevalence. Its near-perfect seed-only score exposes repeated condition structure, not novelty. Pooled out-of-fold AUROC can be distorted by differing fold priors, including near-zero prevalence scores on fault holdouts, so report within-fold performance where both labels occur, group-aware intervals and proper scoring rules on future independent tests; do not treat those low scores as a meaningful negative baseline to beat. Persistent-fault transfer is poor. Only 58 anchors and a handful of fault families are included; repeated conditions and common seeds prohibit independent-row inference. No guarantee or deployed calibration claimed. Raw row-level trajectories not retained in V3; code, anchor summaries and block-score traces support reproduction, but full archival raw traces and checksums are needed for future confirmatory work.

## Exact model-conditional obstruction
Given rational constraints A x <= b, finite box l <= x <= u, nonnegative weights w, define c = w^T A. Every feasible x would satisfy c x <= w^T b. Over the box, the exact minimum of c x is the sum of c_j l_j for c_j >= 0 and c_j u_j otherwise. A strictly positive difference between this minimum and w^T b is a contradiction. The checker evaluates it with rational arithmetic, accounting for any residual from numerical dual proposal. Failure to find weights means unresolved. For a valid relaxation, this rules out feasibility for the exact bounded mathematical model only. It does not certify real-plant or simulator impossibility; construction of a matching relaxation with justified error bounds remains open.

## Related-work positioning (targeted scan; no claim of exhaustive novelty)
- Downs & Vogel original benchmark: https://doi.org/10.1016/0098-1354(93)80018-I.
- Ricker 1996 decentralized control and NMPC comparison: https://doi.org/10.1016/0959-1524(96)00031-5. Control recovery itself is established; our differentiator must be mining conditional evidence, not claiming a new controller by running existing feedback.
- TEP monitoring benchmark: https://doi.org/10.1016/S1474-6670(17)42405-0. Detection/localization versus whether a defined policy can produce a verified simulator witness.
- Tebjou et al. 2023, data-driven reachability and conformal prediction: https://proceedings.mlr.press/v204/tebjou23a.html. Distinguish statistical reach-set estimation from finite policy-library evidence.
- Dietrich et al. 2024, scenario-optimization reachability: https://proceedings.mlr.press/v242/dietrich24a.html. Do not equate our empirical coverage with formal probabilistic correctness.
- Hashemi et al. 2025 PCA-DDReach: https://proceedings.mlr.press/v288/hashemi25a.html.
- Nath et al. 2026 Koopman reachability with conformal coverage: https://proceedings.mlr.press/v331/nath26a.html. Addresses model-error correction; our model-conditional checker requires valid bounds and does not supply these.
- Simulator API and controller: https://khalidlabs.com/tep-studio/reference/api/ and https://khalidlabs.com/tep-studio/control/. Pin package, native kernel, controller and version; assess licenses before release.

## Next P0/P1
- Freeze confirmatory target-band/quality definitions, sampled and continuous validity distinction, reference timestep, horizon and fault seeds. Compare to independently documented nominal and fault benchmark traces. Pilot findings informed the next design; use wholly new seeds and more fault families, multiple operating modes if supported.
- Extend policy library with scientifically justified simulation-only baselines and matched search budgets; explicitly separate fixed known-dynamics oracle from learned predictive methods. Report witness yield versus budget, compute, abstention, and paired group-level intervals.
- Add condition-aware and temporal models, uncertainty calibration on separate groups, evaluate joint unseen scenario transfer. Broaden benchmark beyond one simulator, report negative results and abstain when unsupported.
- Build actual matching mathematical outer relaxation and exact-checkable certificate, including justified model uncertainty; otherwise keep model-conditional obstructions out of empirical claims.
- Provisional DMKD target; data mining novelty/transfer and robust evidence are central. No submission yet.

## Reproduce
From V3 root: install starter package (`pip install -e .`), then `pip install tep-studio==0.1.1 pytest`. Run with `PYTHONPATH=src` and `OPENBLAS_NUM_THREADS=1`.
- `pytest -q`
- `python tep_benchmark_v3.py`
- `python -c "import tep_benchmark_v3 as b; b.FAULTS=(1,5); b.DURS=(.25,1.5); b.main(.0005,b.SEEDS[:2],'fine')"`
- `python -c "import tep_benchmark_v3 as b; b.FAULTS=(2,4,6); b.DURS=(.25,.75); b.main(.0005,b.SEEDS[:2],'fine_positive')"`
- `python mine_atlas_v3.py`; `python verify_v3.py`; `python make_v3_figures.py`.
Legacy notes and V2 synthetic evidence included for continuity; do not combine V2 and V3 outcomes as independent observations.
