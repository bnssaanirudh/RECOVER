# RECOVER-MTS — Codex / Antigravity Implementation Prompts

## How to use this file

Use these prompts **sequentially**, one prompt per coding task. Give the coding agent the repository root and tell it to modify the existing code rather than creating an unrelated prototype.

Non-negotiable rules for every prompt:

1. Preserve restartability: every long experiment must save incremental outputs to `RunStore`.
2. Never overwrite a completed result silently. Add versioned outputs or require an explicit `--force`.
3. Every stochastic experiment must log the seed and configuration snapshot.
4. Unit tests must use the lightweight synthetic backend; integration tests for TEP are separate.
5. Do not fabricate benchmark numbers, simulator limits, fault definitions, or literature claims.
6. Real TEP safety limits, manipulated variables, fault semantics and controller APIs must come from the chosen verified TEP implementation/documentation.
7. `Certified unrecoverable` may only be emitted when the **outer relaxation itself is infeasible under valid bounds**. SCP failure is `undetermined`.
8. A local SCP solution is not a global optimum.
9. All model-selection data, statistical certification data, and final test data must remain disjoint.
10. Commit only code that passes the repository tests.

---

## Prompt 0 — Audit the starter repository

You are working on a research codebase called **RECOVER-MTS**, intended to study recoverability of anomalous multivariate dynamical systems.

Read the entire repository before editing.

Tasks:
- Map the modules, notebooks, configuration, and persistence conventions.
- Run `python -m compileall src`.
- Run `pytest -q`.
- Identify any incorrect assumptions, fragile paths, non-resumable loops, missing validation, or numerical issues.
- Fix only defects that prevent the existing synthetic smoke pipeline from working.
- Do not add new research features yet.
- Produce `docs/AUDIT.md` containing:
  - repository map,
  - tests executed,
  - failures found,
  - fixes made,
  - remaining technical debt.
- Re-run all tests.

Acceptance:
- synthetic tests pass,
- project imports with `pip install -e .`,
- no experiment writes outside the configured run store,
- notebooks import the package rather than duplicating core algorithms.

---

## Prompt 1 — Harden storage, manifests and resume semantics

Strengthen `recover_mts.utils.storage.RunStore`.

Requirements:
- atomic writes: write to temporary file then rename,
- JSON, pickle/joblib, parquet and NumPy array helpers,
- SHA-256 manifest generation,
- stage-level lock files,
- explicit status values: `pending`, `running`, `done`, `failed`,
- resumable batch registry containing batch id, seed range, row count, checksum, timestamps and config hash,
- never mark a stage `done` before all expected outputs exist and checksums validate,
- recovery from interrupted writes,
- human-readable `status/summary.json`.

Add tests simulating:
- interruption before rename,
- partially completed batch set,
- duplicate batch request,
- changed config hash,
- checksum mismatch.

Do not depend on Google Drive directly in the core package; Drive is simply a filesystem root selected by notebooks.

---

## Prompt 2 — Make experiment configuration immutable and reproducible

Introduce a typed experiment configuration layer.

Requirements:
- dataclass or Pydantic model for all current YAML sections,
- validation of dimensions, positive horizons, severity values, split sizes, margins, solver settings,
- canonical serialization and SHA-256 config hash,
- snapshot config into each stage directory,
- store git commit hash when git is available,
- record package versions and Python version,
- fail loudly when resuming a stage with a different config unless `allow_config_mismatch=True`.

Add `recover_mts.utils.provenance`.

Acceptance:
- one command can print a complete reproducibility record,
- tests cover config hashing and mismatch detection.

---

## Prompt 3 — Implement the real Tennessee Eastman adapter

Implement `recover_mts.sim.tep_adapter.TEPBackend` against a **specific verified open TEP simulator**.

Before coding:
- inspect that simulator's source and documentation,
- write `docs/TEP_BACKEND_DECISION.md` containing exact repository/package version, supported faults, measured variables, manipulated variables/setpoints, time step, controller layer, fault injection API, shutdown logic, and licensing.

Adapter contract:
- deterministic `reset(seed, fault_id, severity, onset)`,
- `step(action)`,
- `simulate(...)`,
- `SimSpec` with exact actionable controls and operational limits,
- map raw simulator channels to normalized research channels,
- expose both normalized and raw units,
- preserve the regulatory control layer if the experiment operates on setpoints,
- support intervention latency/delay if simulator semantics provide it,
- detect simulator shutdown separately from ordinary safe-envelope violation.

Tests:
- nominal seeded replay is deterministic,
- zero intervention matches simulator baseline,
- each supported fault can be injected,
- actions are clipped and slew-limited correctly,
- normalization round-trip test,
- safety/shutdown mapping test.

Do **not** guess any TEP variable limits or fault magnitudes. If a requested value cannot be established from the implementation/documentation, leave it configurable and document the gap.

---

## Prompt 4 — Build the TEP oracle recoverability pilot

Upgrade the oracle module for the real TEP backend.

Goal:
Estimate whether each abnormal episode is recoverable under admissible interventions. This is an empirical oracle, not a proof.

Implement at least:
- CEM / random shooting,
- optional CMA-ES if dependency is lightweight,
- warm starts across neighboring deadlines,
- vectorized or multiprocessing evaluation where safe,
- strict per-episode compute budget,
- deterministic seed schedule,
- checkpoint every episode or small batch.

For each episode save:
- episode id,
- fault,
- severity,
- operating mode if available,
- onset,
- alarm time,
- initial violation,
- best control sequence,
- best state rollout,
- recovery status,
- recovery time,
- control cost,
- violated constraints over time,
- optimizer budget used.

Add a script that produces the initial `oracle_recoverability.parquet`.

Never label `oracle_not_found` as mathematically unrecoverable. Keep that distinction explicit.

---

## Prompt 5 — Generate intervention-aware surrogate data

Build a reproducible dataset generator for surrogate identification.

Requirements:
- nominal runs with bounded randomized excitation,
- faulted runs with bounded randomized excitation,
- retain shutdown/tripped episodes rather than silently deleting them,
- no leakage by overlapping windows across splits,
- split by episode id into:
  - train,
  - validation,
  - selection,
  - certification,
  - final test,
- persist split assignments before model fitting,
- restartable batches,
- parquet outputs,
- dataset card with distributions and coverage.

Add diagnostics:
- state/action coverage,
- fault/severity counts,
- safety-boundary coverage,
- action-state interaction coverage,
- train/test distribution differences.

---

## Prompt 6 — Implement surrogate benchmark suite

Implement and evaluate:
- ARX,
- EDMDc,
- GRU dynamics,
- sparse bilinear Koopman-style finite-dimensional surrogate.

For the bilinear model:
`z[t+1] = K z[t] + B u[t] + Σ_m u[t,m] N_m z[t] + c`.

Requirements:
- physical state must be directly readable from lifted state,
- intervention-aware multi-step training/evaluation,
- structured/group sparsity option for `N_m`,
- no unsupported claim that the finite model is an exact Koopman representation,
- no forced contractivity unless empirically justified,
- checkpoint trained models,
- horizon-wise rollout metrics,
- errors specifically near operational safety boundaries.

Produce:
- `surrogate_metrics.parquet`,
- fidelity-vs-sparsity plot,
- certifiability-cost proxy: number of nonzero bilinear products.

---

## Prompt 7 — Productionize the SCP recovery planner

Replace the pilot SCP implementation with a robust SCvx-style planner.

Requirements:
- exact bilinear rollout after every QP solve,
- trust-region accept/reject update using actual vs predicted merit reduction,
- virtual-control feasibility restoration,
- bounded actions,
- slew limits,
- committed/delayed controls,
- shrinking recovery envelope from initially violated state,
- strict recovery margin after deadline,
- warm start across deadlines,
- convergence diagnostics,
- no claim of global optimality.

Return:
- `plan`,
- `undetermined`,
- never `unrecoverable` from SCP alone.

Write solver logs and trajectories to Drive-compatible run store.

Add tests on synthetic cases with known easy/hard recovery.

---

## Prompt 8 — Sound McCormick outer relaxation

Harden `outer_lp_recoverability`.

Requirements:
- prove in documentation that the implemented LP is an **outer relaxation**,
- all product bounds must be valid,
- improve state bounds using safe interval/zonotope propagation where possible,
- use sparse bilinear structure so only nonzero products get auxiliary variables,
- expose LP size and relaxation statistics,
- distinguish:
  - infeasible => certified model-level unrecoverable,
  - feasible => unknown,
  - numerical failure => unknown,
- never convert timeout/numerical failure into a certificate.

Add optional extraction of an infeasibility/Farkas ray if the solver exposes a reliable certificate.

Unit-test the relaxation against tiny bilinear problems that can be brute-forced.

---

## Prompt 9 — Anytime certificate tightening

Implement hierarchical tightening.

Algorithm:
1. solve coarse outer relaxation,
2. if infeasible, stop with certificate,
3. if feasible, score product relaxation gaps,
4. branch the most influential variable/product domain,
5. solve child relaxations,
6. repeat until infeasible, gap/budget criterion, or timeout.

Persist the full branch tree so a Colab disconnect can resume.

Report:
- certification outcome,
- nodes explored,
- wall time,
- maximum/mean McCormick gap,
- bounds used,
- reason for stopping.

---

## Prompt 10 — Recovery-time bracketing

Implement search over deadline `T_r`.

For each episode:
- a verified local plan at deadline `T` gives an upper bound,
- a sound infeasible outer relaxation at deadline `T` gives a lower exclusion,
- maintain `[T_L, T_U]`,
- use monotonicity only under fixed intervention/safety assumptions,
- warm start planner and certificate searches.

Never call the bilinear local solution the exact minimum unless lower and upper bounds meet.

Save:
`recovery_time_bounds.parquet`.

---

## Prompt 11 — Selective statistical certification

Implement the five-way data protocol:
- train,
- validation,
- selection,
- certification,
- final test.

Freeze the full pipeline after selection.

On certification episodes:
- run the frozen planner,
- count only actually issued plans,
- execute independent simulator rollouts/seeds,
- count violations,
- compute exact one-sided Clopper-Pearson upper bound.

Document exactly what probability population the certificate refers to.

Do not reuse certification episodes to tune thresholds.

---

## Prompt 12 — Recoverability Atlas

Build population-level mining outputs.

For each `(fault, severity, operating mode)` cell compute:
- Plan / Undetermined / Certified-Unrecoverable counts and rates,
- `[T_L,T_U]`,
- certificate gap,
- recovery cost,
- dominant constraints/bottlenecks,
- oracle-found rate.

Generate:
- atlas parquet,
- heatmaps,
- recovery-time interval plots,
- certificate-coverage plots.

All figures must be regenerated from saved tables, not hard-coded values.

---

## Prompt 13 — Recovery phenotypes and playbooks

Construct episode recoverability signatures from:
- outcome,
- lower/upper recovery time,
- interval width,
- intervention cost,
- bottleneck vector,
- optional control-shape descriptors.

Compare:
- k-medoids,
- hierarchical clustering,
- HDBSCAN if dependency is acceptable.

Select clusters by stability, not by desired narrative.

For successful recovery trajectories:
- normalize controls,
- DTW cluster trajectories,
- extract medoids,
- optionally discretize action changes and mine frequent sequential motifs.

Produce interpretable playbook summaries and bootstrap stability.

---

## Prompt 14 — Counterfactual illusion experiment

Add counterfactual/recourse baselines only after verifying available implementations and licenses.

For every baseline distinguish:
- detector/output validity,
- actual simulator recovery.

Produce the 2×2 table:
- detector normal & simulator safe,
- detector normal & simulator unsafe,
- detector anomalous & simulator safe,
- detector anomalous & simulator unsafe.

Define and report `Counterfactual Illusion Rate` only after the definition is frozen in the protocol.

Do not reinterpret methods that edit arbitrary sensor channels as executable interventions; clearly report whether an actionable mapping exists.

---

## Prompt 15 — WNTR second-domain validation

Add a real controllable WNTR/EPANET network benchmark.

Requirements:
- choose and document a reproducible network,
- define controllable pumps/valves,
- pressure/tank-level safety envelopes,
- failure scenarios,
- intervention delays if relevant,
- use the same three outcomes and recovery-time bracket.

The second domain is a transfer validation; do not alter the method after seeing its test results without creating a new experiment version.

---

## Prompt 16 — Full ablation and robustness suite

Run:
- no bilinear terms,
- no structured sparsity,
- no uncertainty tightening,
- no outer certificate,
- no adaptive tightening,
- no delay constraints,
- no slew constraints,
- no exact-rollout gate.

Sweep:
- horizon,
- latent dimension,
- sparsity,
- intervention budget,
- recovery margin,
- trust-region size.

All sweeps must be resume-safe and save one row per completed configuration.

---

## Prompt 17 — Final paper artifact generator

Create one deterministic reporting command that reads immutable result tables and generates:
- every paper table,
- every figure,
- experiment manifest,
- seed list,
- environment lock,
- model/checkpoint hashes.

Do not permit manually typed result numbers.

Export a `paper_artifacts/` folder plus `reproducibility_manifest.json`.

---

## Prompt 18 — Final red-team audit

Act as a hostile DMKD reviewer and research software auditor.

Check:
- unsupported theoretical claims,
- leakage,
- incorrect conformal/binomial interpretation,
- invalid outer-relaxation direction,
- SCP/global-optimum confusion,
- simulator-vs-model guarantee confusion,
- oracle-not-found vs unrecoverable confusion,
- fabricated numbers,
- unversioned data,
- irreproducible notebook state,
- missing baseline licenses/code,
- certificate numerical failures,
- cherry-picked phenotypes.

Write `docs/FINAL_RED_TEAM.md`.

Fix code defects only; do not rewrite bad experimental results to make them look favorable.

Re-run tests and regenerate the final manifest.
