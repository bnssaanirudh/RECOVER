# RECOVER-MTS reproducibility deposit — version 1.0

**Creator:** Badampudi Agasthya Anirudh, School of Computer Science and Engineering, Vellore Institute of Technology, Vellore, India.

**Scope:** Simulated recovery-witness evaluations of modified Tennessee Eastman, parameterized quadruple-tank and controlled synthetic dynamical systems; no physical plant measurements, patient data or personal research subjects.

## Reproduce the study

1. Unpack this core archive. The source notebooks are in final_work/; CPU scripts and numerical outputs in stage/; historical outcomes in inputs/; verification scripts and outputs in audit/. The supplementary methods are in paper/.
2. Install Python 3.12 and stage/requirements.txt in an isolated environment. Install the separately distributed TEP Studio version 0.1.1 only where permitted; the vendor wheel is excluded.
3. For full available evidence, obtain the separately named original GPU1–GPU4 archives and 24-anchor TEP replay archive from the GitHub repository release assets. Check hashes against the external DEPOSIT_MANIFEST.csv and run SHA-256 verification before extracting. Preserve original archive bytes. The raw tank trajectory array is in stage/results/tank_clean_trajectories.npz.
4. Consult paper/RECOVER_MTS_Supplement.pdf and audit/Audit_Report.md for protocol details and provenance. Rebuild plots from paper/build_figures.py using the included source data, and use the archived CSVs for compact cross-checks.
5. The full historical 486-anchor main-study TEP raw traces are unavailable; the retained historical outcomes and fresh 24-anchor (288 branch) replay are the available evidence. No claim of full historical raw-trace reproduction or physical validation is made.

## Licenses and citation
Original code: MIT. Original generated data, trained benchmark weights, outputs, figures and data documentation: CC BY 4.0. See LICENSE.md for scope and exclusions. Third-party software is not redistributed. Cite the study title and the exact publicly accessible GitHub release or commit URL. Repository: https://github.com/bnssaanirudh/RECOVER. Large evidence archives require upload and public-download verification before submission; no separate DOI is planned. GitHub release assets can accommodate the files exceeding the ordinary Git file size limit.
