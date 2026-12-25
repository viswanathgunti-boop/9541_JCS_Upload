#!/usr/bin/env python3
"""SHAP explanations for the seed-0 scikit-learn Random Forest of run9541.py.

Outputs: shap_global.csv (mean |SHAP| for the attack class), shap_summary.png,
shap_local_examples.json (three flows: top contributing features), and the
raw SHAP matrix shap_values_seed0.npz so every number can be re-derived.
  python shap9541.py --name unsw-nb15 --data "data/unsw/*.csv" --res res_unsw
"""
import argparse, json, sys
import numpy as np, pandas as pd, joblib, shap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home/claude/ids_revision")
from common import DATASETS, load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--res", required=True); ap.add_argument("--n", type=int, default=2000)
a = ap.parse_args()
b = joblib.load(f"{a.res}/model_Random_Forest_seed0.joblib")
X, y, cat = load_dataset(a.name, a.data)
te = b["te"]
rng = np.random.default_rng(0)
sel = rng.choice(len(te), min(a.n, len(te)), replace=False)
Xs = X.iloc[te[sel]]
Z = b["fb"].transform(Xs)
feats = b["features"]
expl = shap.TreeExplainer(b["model"])
sv = expl.shap_values(Z)
sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
imp = np.abs(sv).mean(0)
order = np.argsort(imp)[::-1]
g = pd.DataFrame(dict(rank=np.arange(1, len(feats) + 1), feature=[feats[i] for i in order],
                      mean_abs_shap=imp[order]))
g["share_of_total"] = g.mean_abs_shap / g.mean_abs_shap.sum()
g.to_csv(f"{a.res}/shap_global.csv", index=False)
np.savez_compressed(f"{a.res}/shap_values_seed0.npz", shap=sv, Z=Z, features=np.array(feats), idx=te[sel])
plt.figure(figsize=(7, 5))
shap.summary_plot(sv, Z, feature_names=feats, max_display=10, show=False)
plt.tight_layout(); plt.savefig(f"{a.res}/shap_summary.png", dpi=200); plt.close()
pr = b["model"].predict_proba(Z)[:, 1]
ex = []
for nm, i in (("detected attack", np.where((y[te[sel]] == 1) & (pr >= .5))[0]),
              ("detected normal", np.where((y[te[sel]] == 0) & (pr < .5))[0]),
              ("missed attack", np.where((y[te[sel]] == 1) & (pr < .5))[0])):
    if len(i) == 0: continue
    i = int(i[0]); top = np.argsort(np.abs(sv[i]))[::-1][:5]
    ex.append(dict(case=nm, true_label=int(y[te[sel]][i]), p_attack=float(pr[i]),
                   top_features=[dict(feature=feats[j], shap=float(sv[i, j]), scaled_value=float(Z[i, j])) for j in top]))
json.dump(ex, open(f"{a.res}/shap_local_examples.json", "w"), indent=2)
print(g.head(10).to_string())
