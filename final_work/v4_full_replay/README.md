# Full historical V4 Tennessee Eastman raw replay

The original compact N1 archive contains the 486 historical anchor configurations, 5,832 branch outcomes, calibration, and SHA-256 hashes for all original raw NumPy shards. The original 2.9 GB raw files were omitted from that compact archive. This procedure regenerates them from the pinned simulator and tests the reconstructed bytes against those original hashes.

Run with Python 3.12.16 and the protocol's exact package versions in an isolated environment. TEP Studio is third-party software; obtain and install version 0.1.1 separately under its terms. Do not redistribute the vendor wheel.
 
```sh
python -m pip install tep-studio==0.1.1 numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 scikit-learn==1.8.0 matplotlib==3.10.8
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RECOVER_WORKERS=8 python -u final_work/v4_full_replay/replay_full.py
```

The script executes only the original configuration and simulation cells, reproduces the archived nominal calibration, runs the exact historical scenario roster, checks each raw archive digest and independently re-derives each branch's path validity, dwell and witness. Progress is recorded in verification_progress.jsonl. Completed verified local shards are reusable; do not overwrite historical receipts or describe new timing values as historical. A final summary with 486 byte-identical shards and 5,832 verified branches is required before claiming full raw reconstruction. Reserve at least 4 GB disk space for the shards alone. Generated files belong in release archives rather than ordinary Git history. Do not publish third-party software with the data.

