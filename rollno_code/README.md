1. Environment: Python 3.11+ with `pip install -r requirements.txt` (notebook writes exact installed versions on run).
2. Dataset: Place the downloaded Kaggle `widsdatathon2025` files inside `rollno_code/data/` (or set `WIDS_DATA_DIR`).
3. Run: Execute `jupyter nbconvert --to notebook --execute --inplace run_all.ipynb` top-to-bottom without manual edits.
4. Reproducibility: Global seed `SEED = 42` with single-threaded BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`).
5. Outputs: Saves `outputs/table1.csv`, `outputs/holdout_ids.csv`, `outputs/submission.csv`, `outputs/run_log.txt`, and `outputs/figures/*.png`.
