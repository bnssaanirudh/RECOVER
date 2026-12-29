# RECOVER-MTS

**Beyond Fault Detection: Simulation-Based Recovery Assessment of Multivariate Dynamical Systems under Distribution Shift**

Badampudi Agasthya Anirudh, Vellore Institute of Technology.

This repository contains the author-review manuscript, source and simulated study evidence. The study evaluates finite-budget recovery witness discovery on Tennessee Eastman, four-tank and controlled synthetic systems. Numerical verification does not constitute physical validation.

## Contents

- [Manuscript (PDF)](paper/RECOVER_MTS_Manuscript_Audited.pdf), [LaTeX](paper/RECOVER_MTS_Manuscript_Audited.tex), [supplement](paper/RECOVER_MTS_Supplement.pdf)
- [Publication figures](paper/figures/) and [plot data](paper/plot_data/)
- [Six main notebooks and replay scripts](final_work/), [CPU simulator scripts](stage/), [historical benchmark source](inputs/v3/)
- [Audited evidence](audit/), [compact GPU summaries](final_work/consolidated/), [raw archive index](paper/archive_index.csv)

## Reproducibility

Use Python 3.12 and install dependencies: `python -m pip install -r stage/requirements.txt`. See [assembly instructions](paper/DEPOSIT_README.md) for the original large archives required for exact replay and full raw-trace verification. The compact tables are included; large original GPU archives, the raw 24-anchor TEP archive, and the 25 MB tank trajectory array are not yet hosted here. They are retained by the author. The full historic 486-anchor TEP raw traces are unavailable. The third-party simulator is not redistributed; install its pinned release separately where permitted.

Compile the paper from `paper/` with standard pdfLaTeX. The manuscript uses Elsevier’s `elsarticle` class (3p, single column, Times-style fonts, numbered references). Figure 1 is schematic, not empirical data, and uses an illustrative witness matrix. Figures 2–8 retain the archived numerical results. Full figure regeneration with `python paper/build_figures.py` requires the raw tank trajectory array; the final vector figures and extracted plot CSVs are included.

The manuscript has not been submitted or accepted. An archival DOI is not yet assigned. Original code is MIT-licensed; original research data and outputs are CC BY 4.0. See [licensing scope](LICENSE.md). Third-party materials retain their original terms.
