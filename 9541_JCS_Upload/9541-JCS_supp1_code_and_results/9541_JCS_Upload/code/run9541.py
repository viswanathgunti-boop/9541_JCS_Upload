#!/usr/bin/env python3
"""Manuscript 9541-JCS: Random Forest vs Decision Tree, linear SVM and KNN.

Everything reported in the manuscript's detection tables comes out of this
script.  Protocol: 80/20 stratified train/test split redrawn for each seed;
hyper-parameters chosen ONCE on a validation part of the seed-0 training set
(grid below) and then fixed; scaled features only (no PCA, no profiling).

  python run9541.py --name unsw-nb15 --data "unsw/*.csv" --out res_unsw --seeds 10 --knn-seeds 3
"""
import argparse, json, logging, os, sys, time
import numpy as np, pandas as pd
import joblib
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, "/home/claude/ids_revision")
from common import (DATASETS, FeatureBuilder, hardware_info, load_dataset,
                    metrics, peak_mem_mb)

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--knn-seeds", type=int, default=3)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(f"{a.out}/run.log", "w"),
                              logging.StreamHandler()])
log = logging.getLogger("r9541")
log.info("hardware: %s", hardware_info())

X, y, cat = load_dataset(a.name, a.data)
cfg = DATASETS[a.name]
log.info("records=%d attack_share=%.4f features=%d", len(X), y.mean(), X.shape[1])


def make(kind, p):
    if kind == "Random Forest":
        return RandomForestClassifier(n_jobs=2, random_state=0, **p)
    if kind == "Decision Tree":
        return DecisionTreeClassifier(random_state=0, **p)
    if kind == "Linear SVM":
        return LinearSVC(dual=False, max_iter=3000, random_state=0, **p)
    return KNeighborsClassifier(n_jobs=2, **p)


GRID = {
    "Random Forest": [dict(n_estimators=n, max_depth=d) for n in (100, 200) for d in (10, 20, 30)],
    "Decision Tree": [dict(max_depth=d) for d in (10, 20, None)],
    "Linear SVM": [dict(C=c) for c in (0.1, 1.0, 10.0)],
    "KNN": [dict(n_neighbors=k) for k in (3, 5, 7)],
}


def score(m, Z):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(Z)[:, 1]
    return m.decision_function(Z)


# ---- hyper-parameter search on seed 0 (validation part of training set)
def split(seed):
    idx = np.arange(len(y))
    vc = pd.Series(cat).value_counts()
    strat = cat if vc.min() >= 2 else y
    return train_test_split(idx, test_size=0.20, stratify=strat, random_state=seed)


tr, te = split(0)
tr2, va = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=0)
fb = FeatureBuilder(categorical=cfg["categorical"], seed=0).fit(X.iloc[tr2], y[tr2])
Ztr, Zva = fb.transform(X.iloc[tr2]), fb.transform(X.iloc[va])
if len(va) > 15000:  # KNN search on a validation subsample for speed
    vs = np.random.default_rng(0).choice(len(va), 15000, replace=False)
else:
    vs = np.arange(len(va))
best = {}
for kind, grid in GRID.items():
    res = []
    for p in grid:
        t = time.perf_counter()
        m = make(kind, p).fit(Ztr, y[tr2])
        zz, yy = (Zva[vs], y[va][vs]) if kind == "KNN" else (Zva, y[va])
        f1 = metrics(yy, m.predict(zz))["f1"]
        res.append(dict(model=kind, params=json.dumps(p), val_f1=f1))
        log.info("grid %s %s val_f1=%.4f (%.1fs)", kind, p, f1, time.perf_counter() - t)
    best[kind] = grid[int(np.argmax([r["val_f1"] for r in res]))]
    pd.DataFrame(res).to_csv(f"{a.out}/grid_{kind.replace(' ', '_')}.csv", index=False)
json.dump(best, open(f"{a.out}/selected_hyperparameters.json", "w"), indent=2)
log.info("selected: %s", best)

# ---- repeated 80/20 runs
rows, cost = [], []
for seed in range(a.seeds):
    tr, te = split(seed)
    fb = FeatureBuilder(categorical=cfg["categorical"], seed=seed).fit(X.iloc[tr], y[tr])
    Ztr, Zte = fb.transform(X.iloc[tr]), fb.transform(X.iloc[te])
    for kind in GRID:
        if kind == "KNN" and seed >= a.knn_seeds:
            continue
        t0 = time.perf_counter()
        m = make(kind, best[kind]).fit(Ztr, y[tr])
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = m.predict(Zte)
        t_pred = time.perf_counter() - t0
        sc = score(m, Zte)
        r = metrics(y[te], pred, sc)
        r.update(model=kind, seed=seed, fit_s=t_fit, predict_s=t_pred,
                 per_record_us=1e6 * t_pred / len(te), peak_mem_mb=peak_mem_mb())
        rows.append(r)
        log.info("seed %d %-13s acc=%.4f f1=%.4f fpr=%.4f fit=%.1fs pred=%.2fs",
                 seed, kind, r["accuracy"], r["f1"], r["fpr"], t_fit, t_pred)
        if seed == 0:
            joblib.dump(dict(model=m, fb=fb, features=fb.num_cols + fb.cat_cols,
                             te=te, tr=tr), f"{a.out}/model_{kind.replace(' ', '_')}_seed0.joblib")
            np.savez_compressed(f"{a.out}/pred_{kind.replace(' ', '_')}_seed0.npz",
                                y=y[te], pred=pred, score=sc)
    pd.DataFrame(rows).to_csv(f"{a.out}/main_runs.csv", index=False)

R = pd.DataFrame(rows)
cols = ["accuracy", "precision", "recall", "f1", "fpr", "mcc", "roc_auc", "fit_s", "predict_s", "per_record_us"]
summ = R.groupby("model")[cols].agg(["mean", "std"])
summ.columns = [f"{c}_{s}" for c, s in summ.columns]
summ["n_runs"] = R.groupby("model").size()
summ.to_csv(f"{a.out}/main_summary.csv")
conf = R[R.seed == 0][["model", "TP", "FN", "FP", "TN", "n_test", "n_attack", "n_normal"]]
conf.to_csv(f"{a.out}/confusion_seed0.csv", index=False)

sig = []
rf = R[R.model == "Random Forest"].set_index("seed")
for kind in ("Decision Tree", "Linear SVM", "KNN"):
    o = R[R.model == kind].set_index("seed")
    s = sorted(set(o.index) & set(rf.index))
    d = rf.loc[s, "f1"].values - o.loc[s, "f1"].values
    try:
        p = wilcoxon(d).pvalue if len(s) >= 5 and np.any(d != 0) else float("nan")
    except Exception:
        p = float("nan")
    sig.append(dict(comparison=f"RF vs {kind}", n_pairs=len(s), mean_f1_diff=float(d.mean()),
                    rf_better_in=int((d > 0).sum()), wilcoxon_p=p))
pd.DataFrame(sig).to_csv(f"{a.out}/significance.csv", index=False)
json.dump(dict(dataset=a.name, records=len(X), features=int(X.shape[1]), attack_share=float(y.mean()),
               hardware=hardware_info()), open(f"{a.out}/config.json", "w"), indent=2)
log.info("done\n%s", summ.round(4).to_string())
