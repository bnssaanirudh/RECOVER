# RECOVER-MTS — supplementary methods and evidence

Companion to *Beyond Fault Detection: Simulation-Based Recovery Assessment of Multivariate Dynamical Systems under Distribution Shift*. Audited author-review submission materials, 29 December 2026.

## S1. Evidence hierarchy and experiment accounting

The unit for paired yield is an eligible anchor conditional on disturbance mode, not a branch. The outer bootstrap unit is a TEP seed or a generated system family. The two modes from a common anchor are reported separately. No benchmark-pooled p-value, superiority claim, or real-world safety guarantee is intended.

| Evidence | Scope | Source |
|---|---|---|
| Historical TEP V3 pilot, 840 branches | 720 main, 48 earlier fine, 72 outcome-informed fine; not independent cohorts | inputs/v3/evidence/tep_v3/ |
| Historical V4 TEP, 486 anchors × 2 × 6 = 5,832 | archived compact records; complete original raw traces not available here | inputs/RECOVER_MTS_N1_02c9eae19bed87f5_evidence.zip |
| V4 mining and calibration | distinct development/calibration/test seeds; 66 seen and 26 unseen out-of-band test anchors | inputs/RECOVER_MTS_N2_995272db370790b8_evidence.zip |
| Four-tank, 48 families × 18 anchors = 864 | 15,552 clean branches, 41,472 feedback-stress/clean-repeat branches, 576 MPC, 144 recorded adaptive-solver comparisons (not 57,744 independent observations) | stage/results/ |
| Synthetic S1 | 147,456 planned, 134,495 eligible; GPU1 and GPU2 share identical generated dataset | final_work/consolidated/RECOVER_MTS_GPU1*, GPU2* |
| Synthetic S2a | 221,184 planned, 196,536 eligible; 12 unseen families | final_work/consolidated/RECOVER_MTS_GPU3* |
| Synthetic S2b | 188,416 planned, 167,068 eligible; 20 unseen families; three training seeds | final_work/consolidated/RECOVER_MTS_GPU4* |
| New V3 exact replay | 840 branch records; numerical differences zero in compared files | final_work/tep_fresh/comparison.csv |
| New V4 sampled replay and fresh pilot | 144 historical + 144 new branches; 24 raw anchors; 6 new out-of-band | final_work/v4_replay/summary.json and raw archive |
| Independent tank RHS | 2,000 randomized evaluations, two literature operating points; 20 trajectories, two analytic drains | final_work/physical/ |
| New matched-query PI search | 576 held-out anchor/mode pairs × 2 searches × 3 seeds × 8 queries = 27,648 calls | final_work/gradient_free/ |

All prior GPU runs were completed before this CPU-only consolidation. They were reanalysed and checked against archived manifests, not rerun on a GPU in this phase. The additional 27,648 gradient-free simulator queries are separate from the 57,744 prior tank CPU evaluations. The physical equation checks do not use new laboratory measurements.

## S2. Replay protocol and numerical equivalence

The original V3 benchmark is run with the pinned TEP Studio 0.1.1 simulator. The fresh log and tables are archived. See inputs/v3/tep_benchmark_v3.py for the original CLI; the exact flags and outputs are in the replay logs and generated evidence. The comparison script matches nonnumeric columns, shapes, NaN masks, and all numeric entries (relative tolerance 1e-11, absolute tolerance 1e-12); recorded discrepancy was zero.

The original V4 notebook executes independent nominal-band calibration (eight seeds); the archived and recalibrated band are identical. Then the replay script freezes the archived band for the historical and fresh crossed grids. Historical seed IDs 34001 and 34008 and fresh IDs 35001 and 35002 each cross faults 1, 3, 7 with durations 0.25 and 1.5 h. The same complete simulator/controller snapshot is restored before each branch. The six candidates include five existing-feedback/reset options and the negative control (input hold); both continuations are evaluated. The script independently recomputes validity and dwell from full raw data for each of the 288 branches. Raw trace shards, receipts and checksums are held in the separately packaged raw replay archive.

Historical disagreements: anchor eligibility 0/12; branch outside, sampled validity, dwell, witness, shutdown and reported step count 0/144 each. Maximum anchor score difference 3.55e-15; feature difference 4.55e-13. Fresh seen cleared: learned budget-one 2/4, fixed 0/4. Fresh unseen cleared: 1/2 and 2/2 respectively. Persistent: 0/6 for all pool members. The pilot is not powered or independent at the branch level.

## S3. Exact certificate checker

Let the exact rational model be A z ≤ b, l ≤ z ≤ u. For nonnegative rational weights w, c = Aᵀw. The box-constrained minimum of cᵀz is

    L = sum_j c_j * (l_j if c_j >= 0 else u_j).

Every feasible z would satisfy L ≤ cᵀz ≤ wᵀb. Consequently L − wᵀb > 0 is a sufficient strict infeasibility certificate. If the gap is zero or negative, the checker returns unresolved, not feasible or infeasible.

The numerical LP generates a candidate dual with explicit box rows; the independent verifier converts only explicit decimals / integer / rational input, rejects binary floats at its model boundary, checks dimensions, finite ordered bounds and multiplier nonnegativity, then verifies the exact strict gap. The exact primal check on feasible fixtures evaluates every bound/row. See stage/exact_box.py, stage/certificate_stress.py, stage/results/E7_certificate_stress.csv and E7_rational_fixtures.json. Results: 108/108 constructed infeasible cases certified, 108/108 constructed feasible primal fixtures verified. No observed wrong decision; not a proof of completeness. The theorem does not certify the nonlinear process simulators.

## S4. Uncertainty, contrasts and model selection

- TEP seed-group intervals describe the observed crossed grid. Conformal group coverage is defined on maximum calibration-group nonconformity. Seed groups are few; unseen faults change the distribution. Report 5/8, 6/8 seen and 0/8, 4/8 unseen group coverage, not universal 90% coverage.
- Tank fixed portfolios are development-only greedy marginal coverage; the per-policy logistic fit uses training families. Test-episode counts are 144 per regime/mode. The uncertainty analysis uses family clusters, not 144 independent physical systems. For the corruption and sensitivity experiments, outcomes share initial states and settings.
- S1 binary mining and ranking share the dataset identifier. They are not independent replications. S2a and S2b use fresh generator seeds/configurations. In S2b the training seed mean is calculated within episode/family before bootstrapping family clusters. The latest weighted-family resampling calculation (5,000 replicates, RNG 722) is in final_work/make_paper_figures.py and final_work/consolidated/gpu4_primary_recomputed.csv.
- Selection of the manuscript's primary narrative followed examination of multiple experimental versions. No preregistration or confirmatory error control is claimed. Effect sizes and raw denominators are prioritized over a collection of significance tests.

## S5. Trace-to-claim index

| Manuscript statement | File/record to verify |
|---|---|
| TEP V4 30/66 vs 21/66, budget 1 | N1 zip: budget_summary.csv and paired seed effects |
| TEP V4 held-out faults and uncertainty | N2 zip: metrics, all calibration and test evidence |
| Tank yield and 95% intervals | stage/results/E4_E5_budget_metrics.csv; E5_family_bootstrap.csv |
| Tank probability calibration | stage/results/E4_selector_calibration.csv |
| Feedback-corruption outcomes | stage/results/E4_closedloop_summary.csv and E4_closedloop_branches.csv.gz |
| Tank sensitivity | stage/results/E3_tank_sensitivity.csv |
| Nominal MPC results and solver diagnostics | stage/results/E5_MPC_branches.csv |
| Adaptive solver cross-check | stage/results/E2_solver_validation.csv |
| Independent physical-equation checks | final_work/physical/summary.json |
| Matched-query gain search | final_work/gradient_free/seed_summary.csv, per-query results |
| S1 mining and row coverage | GPU1 metrics.csv / uncertainty.csv; inputs/recover_cpu_audit/recomputed_mining.csv |
| S1 ranking | GPU2 budget_summary.csv and paired_budget_deltas.csv |
| S2a and S2b ranking/effect sizes | GPU3/GPU4 budget_summary.csv; paired_family_bootstrap.csv; GPU4 seed_summary.csv; consolidated recomputation |
| Replay evidence | final_work/tep_fresh/comparison.csv; final_work/v4_replay/summary.json |
| Exact model fixtures | stage/results/E7_certificate_stress.csv; E7_rational_fixtures.json |

## S6. Literature and novelty audit (targeted, not systematic)

| Reference | What it establishes | Defensible distinction |
|---|---|---|
| Downs & Vogel (1993), [DOI](https://doi.org/10.1016/0098-1354(93)80018-I) | Tennessee Eastman computer benchmark | no claim of new process model |
| Ricker (1996), [DOI](https://doi.org/10.1016/0959-1524(96)00031-5) | decentralized TEP control | no new controller claim for reset/feedback variants |
| Venkatasubramanian et al. (2003), [DOI](https://doi.org/10.1016/S0098-1354(02)00160-6) | model-based FDD landscape | diagnosis not equivalent to checked intervention yield |
| Zhang & Jiang (2008), [DOI](https://doi.org/10.1016/j.arcontrol.2008.03.008) | established fault-tolerant control | FTC is prior art; compare portfolio assessment, not claim first recovery method |
| Johansson (2000), [DOI](https://doi.org/10.1109/87.845876) | physical four-tank equations and adjustable zero | use equations for parameterized simulated families, not collected lab data |
| Sargent (2013), [DOI](https://doi.org/10.1057/jos.2012.20) | simulation verification versus validation | replay, solver checks and independent balances support verification only |
| Alanwar et al. (2021), [PMLR](https://proceedings.mlr.press/v144/alanwar21a.html) | data-driven reachable-set overapproximation | finite executed policy examples do not form an outer reachable-set bound |
| Tebjou et al. (2023), [PMLR](https://proceedings.mlr.press/v204/tebjou23a.html) | Christoffel and conformal reach-set estimation | different estimand; no nonlinear exclusion theorem |
| Hashemi et al. (2025), [PMLR](https://proceedings.mlr.press/v288/hashemi25a.html) | statistical probabilistic reachability with PCA | model-conditional witness and distinct observed coverage diagnostics |
| Ovadia et al. (2019), [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html) | uncertainty degradation under dataset shift | assess ranking and uncertainty together; no novel theorem about shift |
| Tibshirani et al. (2019), conformal prediction under covariate shift | coverage under specified weighting assumptions | no assumption-free unseen-family coverage claim |
| Xiao et al. (2023), [DOI](https://doi.org/10.36001/phmconf.2023.v15i1.3578) | deep autoencoder vs PCA for TEP detection | different endpoint, not a numeric recovery baseline |
| Zhou et al. (2024), [DOI](https://doi.org/10.1016/j.psep.2024.03.068) | domain-generalized chemical process diagnosis | evaluate checked control intervention outcomes under shifts |
| Amaran et al. (2016), [DOI](https://doi.org/10.1007/s10479-015-2019-x) | simulation optimization and ranking-and-selection | distinct per-anchor witness-discovery target, not global expected-performance optimization |
| Liu et al. (2024), [DOI](https://doi.org/10.1016/j.automatica.2024.111875) | finite-budget selection with Bayesian marginal improvement | compare query-ordering procedures without claiming a new generic simulation optimization algorithm |
| Adeli and Mazinan (2020), [DOI](https://doi.org/10.1007/s40747-019-0094-3) | controller reconfiguration after Tennessee Eastman fault detection | controller resets and fault accommodation are prior art |
| Mohammadi Ruzbahani (2026a,b), [dataset](https://doi.org/10.5281/zenodo.23830595), [preprint](https://doi.org/10.48550/arXiv.2611.03974) | cost-labelled branched TEP incident-response outcomes with common random numbers | the branching idea overlaps; compare checked target dwell, path validity, fault and family shift and finite-budget witness yield, not cost or regret |

**Allowed central claim:** a paired simulation evaluation protocol for finite-budget witness discovery, with comparative experiments illuminating limits of learned rankings. Do not claim first-ever recovery analysis, general reachability, superior neural recovery, safe real-world control, or validated industrial implementation. The targeted review is not a systematic search and cannot establish absolute novelty.

## S7. Author-side submission checklist

Target: *Simulation Modelling Practice and Theory* (Elsevier). See current [guide for authors](https://www.sciencedirect.com/journal/simulation-modelling-practice-and-theory/publish/guide-for-authors). The manuscript is a working editable LaTeX article, not a submitted publication. The author confirmed sole authorship and correspondence, affiliation and institutional email, contribution roles, no funding or competing interests, originality and exclusive submission, and permission to share publishable research materials excluding third-party software. Before submission, the author must review and approve the final text, figures, references and evidence; confirm the rights and license for the public deposit; obtain the repository identifier and update data availability; and complete the final generative AI declaration. If possible recover the complete historical V4 raw traces or label the limitation explicitly. A lab validation experiment would materially strengthen external validity; no simulated proxy can replace it. No results should be suppressed simply because they are negative.
