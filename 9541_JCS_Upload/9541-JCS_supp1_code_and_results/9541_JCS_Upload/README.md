# 9541-JCS evidence package

Manuscript: An Apache Spark and Random Forest Approach to Network Intrusion Detection: An Empirical Evaluation on UNSW-NB15 and CICIDS2017 with SHAP Explanations.

Everything here comes from ONE new run made in December 2026. The original records behind the earlier 94.7% / 2.9% results are not available and those numbers are withdrawn.

Hardware: 1 VM, 2 vCPUs, 7.8 GB RAM, Python 3.13, scikit-learn 1.9.1, Spark 3.5.3 (local mode only; no multi-node cluster was used).

## Folders
- cicids_sample.csv: the CICIDS2017 sample used (51,670 flows).
- code/: run9541.py (4 models, 10 stratified 80/20 splits, Wilcoxon test), shap9541.py (SHAP, 300 records), spark9541.py (Spark MLlib, 1 and 2 cores), common.py (data loading and cleaning: identifier column dropped, exact duplicates removed), sample_cicids.py (builds the CICIDS2017 sample).
- results_unsw/, results_cicids2017/: main_runs.csv (every split), main_summary.csv, confusion_seed0.csv, significance.csv, selected_hyperparameters.json, grid_*.csv, run.log, config.json, shap_global.csv, shap_summary.png, shap_local_examples.json, spark_mllib.csv and the console logs.
- Saved model and prediction files (.joblib, .npz) are left out because of size; they are recreated by the code.

## Run
python run9541.py --name unsw --data <UNSW-NB15 csv folder> --out results_unsw --seeds 10 --knn-seeds 3
python run9541.py --name cic --data cicids_sample.csv --out results_cicids2017 --seeds 10 --knn-seeds 10
python shap9541.py --name unsw --data <UNSW csv folder> --res results_unsw --n 300
python spark9541.py --cores 1   (and --cores 2)
(Same pattern for the CICIDS2017 SHAP run. Check each script's --help.)

## Data cleaning note
In UNSW-NB15 the identifier column is removed and exact duplicates are dropped: 257,673 rows become 153,684 unique records, 42 features, 44.3% attack.
