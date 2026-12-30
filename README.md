# RECOVER-MTS

**Beyond Fault Detection: Simulation-Based Recovery Assessment of Multivariate Dynamical Systems under Distribution Shift**

Badampudi Agasthya Anirudh, Vellore Institute of Technology.

This repository contains the author-review manuscript, source and simulated study evidence. The study evaluates finite-budget recovery witness discovery on Tennessee Eastman, four-tank and controlled synthetic systems. Numerical verification does not constitute physical validation.

## Contents

- [Manuscript (PDF)](paper/RECOVER_MTS_Manuscript_Audited.pdf), [LaTeX source ZIP](paper/RECOVER_MTS_SIMPAT_LaTeX_Submission.zip), [TeX](paper/RECOVER_MTS_Manuscript_Audited.tex), [supplement](paper/RECOVER_MTS_Supplement.pdf)
- [Publication figures](paper/figures/) and [plot data](paper/plot_data/)
- [Six main notebooks and replay scripts](final_work/), [CPU simulator scripts](stage/), [historical benchmark source](inputs/v3/)
- [Audited evidence](audit/), [compact GPU summaries](final_work/consolidated/), [raw archive index](paper/archive_index.csv)

## Reproducibility

Use Python 3.12 and install dependencies: `python -m pip install -r stage/requirements.txt`. See [assembly instructions](paper/DEPOSIT_README.md), [evidence manifest](paper/DEPOSIT_MANIFEST.csv) and [release checklist](paper/GITHUB_RELEASE_CHECKLIST.md) for the original large archives required for exact replay and full raw-trace verification. The compact tables are included; large original GPU archives, the raw 24-anchor TEP archive, and the 25 MB tank trajectory array are not yet hosted here. They are retained by the author. The full historic 486-anchor TEP raw traces are unavailable. The third-party simulator is not redistributed; install its pinned release separately where permitted.

Compile the paper from `paper/` with standard pdfLaTeX. The manuscript uses Elsevier’s `elsarticle` class (A4 preprint, 12-point single column, numbered references). Figure 1 is schematic, not empirical data, and uses an illustrative witness matrix. Figures 2–8 retain the archived numerical results. Full figure regeneration with `python paper/build_figures.py` requires the raw tank trajectory array; the final vector figures and extracted plot CSVs are included.

The manuscript has not been submitted or accepted. The public GitHub repository is the designated research-data and code location; no separate archival DOI is planned. Large retained evidence files still need to be attached and verified before submission. Original code is MIT-licensed; original research data and outputs are CC BY 4.0. See [licensing scope](LICENSE.md). Third-party materials retain their original terms.
