# RECOVER-MTS reproducibility deposit: assembly instructions

The study datasets are simulated; no clinical data, private subjects, or new physical plant measurements were collected. The following **six original/revised archives** together form the recommended public reproducibility deposit. Verify author rights and license and review contents before public release. Do not upload the third-party TEP Studio wheel, vendor packages or local credentials. The experiment evidence referenced in the article is not represented by this editorial bundle alone.

1. RECOVER_MTS_Repository_Core_Audited.zip (audited scripts, notebooks, CPU evidence, compact summaries, figure files, audit records)
2. RECOVER_MTS_TEP_Raw_Replay_24_Anchors.zip (24 retained anchor shards; 288 branches)
3. RECOVER_MTS_GPU1_1d2daa4e7d8b3028_evidence.zip
4. RECOVER_MTS_GPU2_ec3ad049f7af31b2_evidence.zip
5. RECOVER_MTS_GPU3_4f5d150bf4682bd2_evidence.zip
6. RECOVER_MTS_GPU4_3b178fc6eecd1948_evidence.zip

The original four GPU archive hashes appear in `archive_index.csv`. The exact retained replay ZIP SHA-256 reported at creation was `861bc12811d4a9cbca8c6fdf949f7c3deafbef98340e14f2d2d89017fd6fc65f`. Check that downloaded file before the deposit. Never replace original archives with re-zipped copies when comparing their file hashes.

Suggested persistent repository: Zenodo. Deposit title: **RECOVER-MTS: Reproducibility Data and Code for Simulation-Based Recovery Assessment under Distribution Shift**. Creator: Badampudi Agasthya Anirudh, Vellore Institute of Technology. Resource type: dataset with accompanying software. Description: computational recovery-witness evaluation across Tennessee Eastman, quadruple-tank and synthetic dynamical benchmarks, including simulation trace subsets, per-episode results, numerical verification, audit scripts and deterministic figure generation. Keywords: process simulation; recoverability; multivariate time series; distribution shift; reproducibility; fault recovery. The author must select and approve the license and confirm third-party rights before publication. The public working repository is https://github.com/bnssaanirudh/RECOVER. No archival DOI has been minted.

Record the actual persistent DOI/URL in manuscript Data and code availability before submitting. The existing Library files are personal file storage and **not** a substitute for a public deposition URL. The source deposit does not include the full original historical V4 raw traces, only compact historical outcomes and the 24-anchor replay. No actual physical plant measurements were collected.


The working repository retains compact evidence; the four larger GPU ZIPs, 24-anchor raw replay ZIP and tank trajectory NPZ are separately held by the author and are not yet mirrored here.
