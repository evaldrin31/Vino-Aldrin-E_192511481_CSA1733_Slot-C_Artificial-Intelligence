# HELIOS-AI - why RF and IF? run the common alternatives on the exact same data and splits
import json, time, pickle, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, recall_score, precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC, OneClassSVM
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.covariance import EllipticEnvelope
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
from features import build_rf_table, RF_FEATURES, window_features, IF_FEATURES

t = pd.read_csv("data/trips_flagged.csv", parse_dates=["start_ts", "end_ts"])
df = build_rf_table(t)
X, y, g = df[RF_FEATURES].values, df["label"].values, df["rider_id"].values
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7).split(X, y, g))
sc = lambda m: make_pipeline(StandardScaler(), m)
models = {
 "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=7),
 "Logistic Regression": sc(LogisticRegression(max_iter=2000, class_weight="balanced")),
 "Decision Tree (single)": DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, class_weight="balanced", random_state=7),
 "Naive Bayes": GaussianNB(),
 "KNN (k = 15)": sc(KNeighborsClassifier(15)),
 "SVM (RBF kernel)": sc(SVC(class_weight="balanced", random_state=7)),
 "XGBoost (class-balanced)": XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=7, n_jobs=-1, eval_metric="mlogloss"),  # depth 2 picked by grouped CV on training riders
 "Compact RF (25 trees, depth 6)": RandomForestClassifier(n_estimators=25, max_depth=6, min_samples_leaf=100, class_weight="balanced", n_jobs=1, random_state=7),
 "Neural network (MLP)": sc(MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=7)),
}
SVM_N = 12000  # SVM training is O(n^2); trained on a 12,000-row sample of the training set
rng = np.random.default_rng(7)
out = {}
for n, m in models.items():
    idx = tr if not n.startswith("SVM") else rng.choice(tr, SVM_N, replace=False)
    kw = {"sample_weight": compute_sample_weight("balanced", y[idx])} if n.startswith("XGBoost") else {}
    t0 = time.perf_counter(); m.fit(X[idx], y[idx], **kw); ttrain = time.perf_counter() - t0
    t0 = time.perf_counter(); p = m.predict(X[te]); tpred = (time.perf_counter() - t0) / len(te) * 1e3
    # single-sample latency (what the live backend does)
    one = X[te][:1]; t0 = time.perf_counter()
    for _ in range(20): m.predict(one)
    t1 = (time.perf_counter() - t0) / 20 * 1e3
    f1c = f1_score(y[te], p, average=None)
    nodes = sum(e.tree_.node_count for e in m.estimators_) if hasattr(m, "estimators_") and n.endswith(("Forest", ")")) and "RF" in n or n == "Random Forest" else None
    out[n] = dict(acc=accuracy_score(y[te], p), f1=f1_score(y[te], p, average="macro"), f1_high=f1c[2],
                  train_s=ttrain, ms_per_row=tpred, ms_single=t1, size_kb=len(pickle.dumps(m)) / 1024, tree_nodes=nodes)
    print(f"{n:24s} F1 {out[n]['f1']:.3f} HIGH {f1c[2]:.3f} acc {out[n]['acc']:.3f} train {ttrain:6.1f}s single {t1:6.2f}ms size {out[n]['size_kb']:8.0f}KB", flush=True)
# grouped 5-fold CV for the strongest few, to make sure the ranking is not luck of one split
for n in ["Random Forest", "Compact RF (25 trees, depth 6)", "Logistic Regression", "Neural network (MLP)"]:
    cv = cross_val_score(models[n], X, y, groups=g, cv=GroupKFold(5), scoring="f1_macro", n_jobs=1)
    out[n]["cv_mean"], out[n]["cv_std"] = cv.mean(), cv.std(); print(n, "CV", cv.mean().round(3), cv.std().round(3), flush=True)

# ---------------- anomaly detectors ----------------
w = window_features(t); w = w[w["window"] > 0].reset_index(drop=True)
W, yt = w[IF_FEATURES].values, w["anomaly_truth"].values
det = {
 "Isolation Forest": lambda: IsolationForest(n_estimators=300, contamination=0.03, random_state=7),
 "One-Class SVM": lambda: make_pipeline(StandardScaler(), OneClassSVM(nu=0.03, gamma="scale")),
 "Local Outlier Factor": lambda: make_pipeline(StandardScaler(), LocalOutlierFactor(n_neighbors=35, contamination=0.03, novelty=True)),
 "Elliptic Envelope (Gaussian)": lambda: EllipticEnvelope(contamination=0.03, random_state=7),
}
aout = {}
for n, mk in det.items():
    score, flag = np.zeros(len(w)), np.zeros(len(w), int); t0 = time.perf_counter()
    for a, b in GroupKFold(4).split(W, groups=w["rider_id"]):
        m = mk().fit(W[a]); score[b] = -m.score_samples(W[b]); flag[b] = (m.predict(W[b]) == -1).astype(int)
    aout[n] = dict(auc=roc_auc_score(yt, score), recall=recall_score(yt, flag), precision=precision_score(yt, flag, zero_division=0),
                   f1=f1_score(yt, flag), flagged=int(flag.sum()), s=time.perf_counter() - t0)
# autoencoder: small MLP that reconstructs normal windows; error = anomaly score, top 3% flagged
score = np.zeros(len(w)); t0 = time.perf_counter()
for a, b in GroupKFold(4).split(W, groups=w["rider_id"]):
    s_ = StandardScaler().fit(W[a]); A, B = s_.transform(W[a]), s_.transform(W[b])
    ae = MLPRegressor(hidden_layer_sizes=(8, 3, 8), max_iter=500, random_state=7).fit(A, A)
    score[b] = ((ae.predict(B) - B) ** 2).mean(1)
flag = (score >= np.quantile(score, 0.97)).astype(int)
aout["Autoencoder (neural)"] = dict(auc=roc_auc_score(yt, score), recall=recall_score(yt, flag), precision=precision_score(yt, flag, zero_division=0), f1=f1_score(yt, flag), flagged=int(flag.sum()), s=time.perf_counter() - t0)
# fixed threshold rule: flag if any delta feature is more than 3 standard deviations away
z = np.abs((W - W.mean(0)) / (W.std(0) + 1e-9)); score = z.max(1); flag = (score > 3).astype(int)
aout["3-sigma threshold rule"] = dict(auc=roc_auc_score(yt, score), recall=recall_score(yt, flag), precision=precision_score(yt, flag, zero_division=0), f1=f1_score(yt, flag), flagged=int(flag.sum()), s=0.0)
for n, r in aout.items(): print(f"{n:30s} AUC {r['auc']:.3f} recall {r['recall']:.3f} prec {r['precision']:.3f} F1 {r['f1']:.3f} flagged {r['flagged']} {r['s']:.1f}s")
json.dump({"classifiers": out, "anomaly": aout, "svm_train_rows": SVM_N, "test_rows": int(len(te))}, open("results/model_comparison.json", "w"), indent=2, default=float)
