#!/usr/bin/env python3
"""Spark MLlib Random Forest on the same 80/20 seed-0 split (single machine).

Trains the MLlib Random Forest with the hyper-parameters chosen in run9541.py,
reports its detection metrics, and measures inference throughput with
local[1] and local[2] (one JVM per run).  Rows are appended to --out/spark_mllib.csv.
No multi-node cluster is used and none is claimed.

  python spark9541.py --name unsw-nb15 --data "data/unsw/*.csv" --res res_unsw --cores 1
"""
import argparse, json, os, sys, time, csv
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
sys.path.insert(0, "/home/claude/ids_revision")
from common import DATASETS, FeatureBuilder, load_dataset, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--res", required=True); ap.add_argument("--cores", type=int, required=True)
ap.add_argument("--replicate-to", type=int, default=150000)
ap.add_argument("--trees", type=int, default=100)
ap.add_argument("--depth", type=int, default=20)
a = ap.parse_args()

best = dict(n_estimators=a.trees, max_depth=a.depth)  # MLlib setting (smaller than the scikit-learn grid winner to fit in driver memory)
X, y, cat = load_dataset(a.name, a.data)
cfg = DATASETS[a.name]
idx = np.arange(len(y)); vc = pd.Series(cat).value_counts()
tr, te = train_test_split(idx, test_size=0.20, stratify=cat if vc.min() >= 2 else y, random_state=0)
fb = FeatureBuilder(categorical=cfg["categorical"], seed=0).fit(X.iloc[tr], y[tr])
Ztr, Zte = fb.transform(X.iloc[tr]), fb.transform(X.iloc[te])

from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.linalg import Vectors
from pyspark.sql import functions as F

spark = (SparkSession.builder.master(f"local[{a.cores}]").appName("9541")
         .config("spark.driver.memory", "5g").config("spark.ui.enabled", "false")
         .config("spark.sql.shuffle.partitions", str(max(2, a.cores * 2))).getOrCreate())
spark.sparkContext.setLogLevel("ERROR")


def to_df(Z, yy):
    rows = [(Vectors.dense(z.tolist()), int(l)) for z, l in zip(Z, yy)]
    return spark.createDataFrame(rows, ["features", "label"])


dtr, dte = to_df(Ztr, y[tr]).cache(), to_df(Zte, y[te]).cache()
dtr.count(); dte.count()
t = time.perf_counter()
rf = RandomForestClassifier(numTrees=best["n_estimators"], maxDepth=min(best["max_depth"] or 30, 30),
                            seed=0, maxBins=64)
model = rf.fit(dtr)
fit_s = time.perf_counter() - t
pred = model.transform(dte).select("prediction", "probability").toPandas()
p = pred["prediction"].to_numpy().astype(int)
sc = np.array([v[1] for v in pred["probability"]])
m = metrics(y[te], p, sc)

# throughput: replicate the test features to ~replicate-to records
k = max(1, a.replicate_to // len(te))
big = dte.select("features").crossJoin(spark.range(k).withColumnRenamed("id", "rep")).repartition(a.cores * 4).cache()
n_big = big.count()
times = []
for _ in range(2):
    t = time.perf_counter()
    model.transform(big).agg(F.sum("prediction")).collect()
    times.append(time.perf_counter() - t)
tp = n_big / np.median(times)
# micro-batch latency: 5,000 records
b5 = dte.select("features").limit(5000).cache(); b5.count()
bt = []
for _ in range(5):
    t = time.perf_counter(); model.transform(b5).agg(F.sum("prediction")).collect(); bt.append(time.perf_counter() - t)
row = dict(dataset=a.name, cores=a.cores, numTrees=best["n_estimators"], maxDepth=min(best["max_depth"] or 30, 30),
           fit_s=fit_s, accuracy=m["accuracy"], precision=m["precision"], recall=m["recall"], f1=m["f1"],
           fpr=m["fpr"], roc_auc=m.get("roc_auc"), n_replicated=n_big, infer_s_median=float(np.median(times)),
           records_per_s=tp, batch5000_median_ms=1000 * float(np.median(bt)), batch5000_p95_ms=1000 * float(np.percentile(bt, 95)))
path = f"{a.res}/spark_mllib.csv"
new = not os.path.exists(path)
with open(path, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(row));
    if new: w.writeheader()
    w.writerow(row)
print(row)
spark.stop()
