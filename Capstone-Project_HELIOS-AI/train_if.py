# HELIOS-AI - Isolation Forest: flags unusual 20-trip windows (sudden behaviour change or a faulty sensor)
import json, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from features import window_features, IF_FEATURES

CONTAM = 0.03
t = pd.read_csv("data/trips_flagged.csv", parse_dates=["start_ts", "end_ts"])
w = window_features(t)
w = w[w["window"] > 0].reset_index(drop=True)   # first window has no history to compare against
print(f"windows={len(w)} riders={w['rider_id'].nunique()} truly anomalous={w['anomaly_truth'].sum()}")

# unsupervised: truth labels are NOT used for training. Each rider is scored by a model that never saw them.
score, flag = np.zeros(len(w)), np.zeros(len(w), int)
for tr, te in GroupKFold(4).split(w, groups=w["rider_id"]):
    iso = IsolationForest(n_estimators=300, contamination=CONTAM, random_state=7).fit(w.iloc[tr][IF_FEATURES])
    score[te] = -iso.score_samples(w.iloc[te][IF_FEATURES])   # higher = more anomalous
    flag[te] = (iso.predict(w.iloc[te][IF_FEATURES]) == -1).astype(int)
yt = w["anomaly_truth"].values
tn, fp, fn, tp = confusion_matrix(yt, flag, labels=[0, 1]).ravel()
res = {"windows": int(len(w)), "true_anomalies": int(yt.sum()), "flagged": int(flag.sum()),
       "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
       "precision": precision_score(yt, flag, zero_division=0), "recall": recall_score(yt, flag),
       "f1": f1_score(yt, flag), "roc_auc": roc_auc_score(yt, score)}
truth = pd.read_csv("data/riders_truth.csv").set_index("rider_id")
kind = w["rider_id"].map(truth["injected_anomaly"]).fillna("")
res["recall_by_anomaly_type"] = {k: float(flag[(yt == 1) & (kind == k)].mean()) for k in ["sudden_alcohol", "sensor_fault"]}
res["false_positive_archetypes"] = w[(flag == 1) & (yt == 0)]["rider_id"].map(truth["archetype"]).value_counts().to_dict()
print(json.dumps(res, indent=2, default=float))

plt.figure(figsize=(7, 4))
bins = np.linspace(score.min(), score.max(), 40)
plt.hist(score[yt == 0], bins, alpha=.7, label="normal", color="#38bdf8")
plt.hist(score[yt == 1], bins, alpha=.8, label="injected anomaly", color="#ef4444")
plt.yscale("log"); plt.xlabel("anomaly score (higher = more unusual)"); plt.ylabel("windows (log)")
plt.legend(); plt.title("Isolation Forest - out-of-fold scores"); plt.tight_layout()
plt.savefig("results/if_score_distribution.png", dpi=150); plt.close()

iso = IsolationForest(n_estimators=300, contamination=CONTAM, random_state=7).fit(w[IF_FEATURES])
joblib.dump({"model": iso, "features": IF_FEATURES}, "models/if_anomaly.joblib")
json.dump(res, open("results/if_metrics.json", "w"), indent=2, default=float)
print("saved models/if_anomaly.joblib")
