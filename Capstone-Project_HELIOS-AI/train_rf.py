# HELIOS-AI - Random Forest: predicts a rider's risk tier for the next 20 trips from past behaviour
import json, os, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score, accuracy_score
from features import clean_events, trip_flags, build_rf_table, RF_FEATURES, TIERS

os.makedirs("models", exist_ok=True); os.makedirs("results", exist_ok=True)
raw = pd.read_csv("data/raw_events.csv")
ev = clean_events(raw)
print(f"raw events {len(raw)} -> after dedup {len(ev)}")
t = trip_flags(pd.read_csv("data/trips.csv"), ev)
t.to_csv("data/trips_flagged.csv", index=False)
df = build_rf_table(t)
X, y, groups = df[RF_FEATURES], df["label"], df["rider_id"]
print("rows", len(df), "label counts", dict(y.value_counts().sort_index()))

# split by RIDER so the test set has riders the model has never seen (avoids leakage between consecutive trips)
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7).split(X, y, groups))
rf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                            class_weight="balanced", n_jobs=-1, random_state=7)
rf.fit(X.iloc[tr], y.iloc[tr])
pred = rf.predict(X.iloc[te])

# baselines so we can see if the forest actually adds anything
yt = y.iloc[te]
majority = np.full(len(te), y.iloc[tr].mode()[0])
Xt = X.iloc[te]
rule = np.where(Xt["alcohol_rate_30"] > 0, 2, np.where(Xt["helmet_rate_10"] > 0.1, 1, 0))
res = {
    "train_riders": int(groups.iloc[tr].nunique()), "test_riders": int(groups.iloc[te].nunique()),
    "rf": {"accuracy": accuracy_score(yt, pred), "macro_f1": f1_score(yt, pred, average="macro")},
    "rule_baseline": {"accuracy": accuracy_score(yt, rule), "macro_f1": f1_score(yt, rule, average="macro")},
    "majority_baseline": {"accuracy": accuracy_score(yt, majority), "macro_f1": f1_score(yt, majority, average="macro")},
    "report": classification_report(yt, pred, target_names=TIERS, output_dict=True),
}
cv = cross_val_score(rf, X, y, groups=groups, cv=GroupKFold(5), scoring="f1_macro", n_jobs=-1)
res["cv_macro_f1_mean"], res["cv_macro_f1_std"] = cv.mean(), cv.std()
print(classification_report(yt, pred, target_names=TIERS))
print("RF macro-F1 %.3f | rule %.3f | majority %.3f | 5-fold grouped CV %.3f ± %.3f" % (
    res["rf"]["macro_f1"], res["rule_baseline"]["macro_f1"], res["majority_baseline"]["macro_f1"], cv.mean(), cv.std()))

ConfusionMatrixDisplay(confusion_matrix(yt, pred), display_labels=TIERS).plot(cmap="Blues")
plt.title("Random Forest - test riders"); plt.tight_layout(); plt.savefig("results/rf_confusion_matrix.png", dpi=150); plt.close()
imp = pd.Series(rf.feature_importances_, index=RF_FEATURES).sort_values()
imp.plot.barh(figsize=(7, 5), color="#38bdf8"); plt.title("Random Forest feature importance")
plt.tight_layout(); plt.savefig("results/rf_feature_importance.png", dpi=150); plt.close()
res["feature_importance"] = imp.sort_values(ascending=False).round(4).to_dict()

rf.fit(X, y)   # final model on all riders for the backend
joblib.dump({"model": rf, "features": RF_FEATURES}, "models/rf_risk.joblib")
json.dump(res, open("results/rf_metrics.json", "w"), indent=2, default=float)
print("saved models/rf_risk.joblib")
