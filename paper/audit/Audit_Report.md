# RECOVER-MTS final evidence audit
**29 December 2026 | Target: Simulation Modelling Practice and Theory (Elsevier)**

**Decision:** author-review ready, not yet journal-submitted. The retained experimental evidence supports a bounded simulation-methodology paper. No further GPU training is needed for this manuscript's existing claims. No claim of universal superiority, certified nonlinear infeasibility, or physical plant validation is supported. The final public data/code archival link, author review, and journal upload remain outstanding.

## A. Checks performed and outcomes

All 38 CPU/archival checks and 29 additional headline checks in the attached audit tables passed. These are a count of assertions at different levels, not independent experiments. The independently regenerated eight figure PDFs had pixel-identical rendered contents; the eight PNGs and all plot-data CSVs matched exactly. The revised LaTeX compiled in two passes without undefined cross-references or overfull boxes.

| Area | Recheck performed |
|---|---|
| Archival integrity | Nine original archives matched recorded SHA-256 digests; all 107 manifest-listed members across GPU1–4 and 29 manifest-listed members across N1–2 verified. |
| Historical TEP V3 | Fresh reference and fine-resolution replays previously executed. Recompared all 12 tables (840 branch rows), with zero numeric differences and zero non-numeric disagreements. |
| TEP V4 | Verified 486 anchors and 5,832 branches, 240 eligible out-of-band anchors; recomputed label conjunction, budget summaries, mining metrics and prediction-set flags. Recounted 1,520 top-k evaluations. Nominal reference check: 393/400 blocks from eight separate nominal simulations (blocks are correlated). |
| V4 retained raw replay | Each of the 24 raw anchor shards parsed; all 288 branch witness labels verified against sampled path and dwell conditions (144 historical and 144 fresh). The original 486-anchor raw V4 shard archive is not available. |
| Four-tank | Recomputed clean labels of all 15,552 branches and 2,592 sensitivity-grid rows from retained trajectories and validity flags; refitted selectors and development rankings. Probability difference 1.11e-16. Matched all 80 clean matched-budget rates. |
| Robustness | Reaggregated 41,472 feedback stress/clean-repeat branches (288 summary groups); checked 27,648 continuous-search queries, MPC summary values and 144 adaptive solver comparisons. |
| Physical model verification | Re-executed independent published-equation derivative and equilibrium checks: 2,000 random RHS comparisons; 20 trajectory comparisons, two analytic drains. 144 solver comparison rows had matching labels; maximum sampled integration deviation 0.000437 cm. These verify numerical/structural implementation, not physical experiments. |
| Exact rational examples | Separately reconstructed 108 primal witnesses and 108 exact strict certificates from retained rational fixtures. |
| GPU1 | Recomputed AUROC, AP, Brier and four TCN empirical coverage values from per-episode predictions. |
| GPU2–4 | Reaggregated all 96, 234 and 384 budget-summary rows respectively from raw per-episode records; checked count, yield, oracle and query information. Reproduced GPU4 family-level weighted bootstrap. |
| Notebooks | Six notebooks checked for executable Python cell syntax (not a fresh GPU rerun). |
| Presentation | Verified previous visual archive checksums and regenerated all eight figures from retained numerical records. Rebuilt 20-page audited article with author metadata. |

## B. Main findings independently reconciled

- Tennessee Eastman seen cleared-fault budget-one: learned 30/66 (45.45%), development-fixed 21/66 (31.82%), a 13.64 percentage-point observed advantage. This advantage is conditional on regime and budget. At two queries fixed reaches 32/66, while learned remains 30/66.
- Tennessee Eastman unseen cleared-fault budget-one: learned 4/26, fixed 2/26; an immediate controller reset gives 8/26. The five-policy oracle finds 19/26 at full budget. No universal learned advantage is established.
- Shifted quadruple-tank cleared-fault budget-two: learned 16.67%, development greedy 77.78%.
- S2b unseen persistent-fault GPU4 robust TCN versus fixed full library: seed-mean difference -0.3742 percentage points; descriptive family bootstrap 95% interval [-0.968, 0.022] percentage points; 31,534 eligible episodes across 20 unseen families. The interval crosses zero; no superiority or equivalence claim.
- Empirical uncertainty coverage degrades under held-out distribution shifts. Nominal coverage is not a guarantee in those regimes.

## C. Scientific and editorial corrections

- Defined eligibility explicitly and bounded query count with min(B,P); distinguished full-library witness ceiling from separate policy classes and exogenous disturbance continuation.
- Distinguished group-disjoint phases from the shared eight-seed seen/unseen fault grids; corrected the language around correlated nominal blocks and solver-comparison counts.
- Stated precisely that all 840 V3 branch records and their associated tables reproduced; only the retained 24 V4 anchor shards allow direct raw-trajectory checks.
- Strengthened literature positioning around simulation optimization, reconfigurable control, and the recent TE-GvA counterfactual TEP dataset and preprint. Shared branching is not claimed as original. The targeted review is not a systematic novelty guarantee.
- Preserved negative findings and model-informed comparator asymmetry rather than claiming learned ranking is universally better.
- Added confirmed author, correspondence, affiliation, contribution roles, funding and competing-interest statements; transparent generative AI preparation disclosure.
- All figure panels are plotted evidence or a reproducible workflow schematic. No primary experimental imagery was generated.

## D. Remaining submission gates

1. Deposit reviewed publishable research materials in a persistent public repository (e.g. Zenodo); include the audited core and the separately retained raw evidence files. Choose an appropriate release license, confirm rights, and record the real repository DOI/URL. Do not publish bundled third-party dependencies. No DOI has been reserved or minted.
2. Replace the pending sentence in the article's Data and code availability section with the real persistent link. Keep the explicit missing-full-V4-raw-archive limitation.
3. Author personally reviews the manuscript, figures, evidence and citations, approves the submitted version and completes the final generative-AI statement. Check any institutional and journal declaration requirements.
4. Upload editable LaTeX source, PDF, separate publication-quality figures, supplementary methods, highlights, cover letter, and declarations to SIMPAT. Select subscription publication if avoiding an open-access APC.

**Residual reviewer risks:** the study is exclusively computational; process realism and actual hardware generalization are unvalidated. The original full V4 trace archive is incomplete. The primary message must remain conditional comparative evidence, not a state-of-the-art learned controller. Group sizes vary and the combined experimental history is developmental; the final primary contrast is descriptive, not a preregistered confirmatory result. Novelty depends on the defensibility of the assessment/verification framework relative to related work. No honest acceptance probability can be inferred from these checks.

Files: `audit/cpu_checks.csv`, `audit/headline_checks.csv`, `audit/integrity.csv`, `audit/family_effects.csv`, and associated logs. The repository core provides runnable audit scripts; original GPU archives and the 24-anchor raw replay archive must be added as instructed.

## Current submission update — 30 December 2026
The public GitHub repository is the sole planned dissemination route. Any earlier recommendation for an independent DOI deposit is superseded. The main source archive is flat as required by Elsevier. The large retained archives must still be uploaded to GitHub and checked for public accessibility; do not claim they are already present. The numerical findings and limitations remain unchanged.
