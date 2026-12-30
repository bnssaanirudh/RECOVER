# GitHub-only research data release checklist
Repository: https://github.com/bnssaanirudh/RECOVER
Verified public on 30 December 2026; no release was listed and the README disclosed that the large evidence files were not hosted. No separate archival DOI is planned.

1. Replace the existing paper/ manuscript PDF, TeX, supplement PDF and sources with the corresponding revised files from this package. The manuscript source requires figures in its own directory: copy the eight root-level figure PDFs alongside it. Retain paper/figures/ for plot regeneration. Keep the old core evidence archive as an immutable snapshot, not as the current manuscript.
2. Upload the five separately retained original archives (GPU1–GPU4 and 24-anchor raw TEP replay) named in DEPOSIT_MANIFEST.csv as GitHub Release assets; create e.g. v1.0.0 and attach each archive without altering its bytes. Include the core archive if desired. GitHub release assets avoid the ordinary Git file limit for the >100 MB files. 
3. Add stage/results/tank_clean_trajectories.npz from the core archive or attach it to the same release. Expected bytes: 25635488; SHA-256: 60a03daa1dec1c46de4892f7b49d16d36a041f0653fba44c037bb22b7f10939d.
4. Include DEPOSIT_MANIFEST.csv and this checklist. Verify each public download against the manifest, verify the tank array hash above, and update README.md with exact release links and the new preprint layout. Third-party simulator software must remain excluded. The historical full 486-anchor raw trace archive is unavailable.
5. Only when the evidence has been uploaded and checked, change the manuscript's availability wording to state that the retained archives are available via the verified release URL; do not represent the missing 486-anchor raw trace archive as available. Author final approval and truthfully completed AI declaration are also required.
6. In Editorial Manager provide the public dataset/release URL. SIMPAT requires research data deposition (Option C); do not use a placeholder DOI.

