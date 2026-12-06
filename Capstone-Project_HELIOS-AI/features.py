# HELIOS-AI - cleaning + feature extraction (shared by training and the live backend)
import numpy as np, pandas as pd

TS_FMT = "%d/%m/%Y %H:%M:%S"
DEDUP_SECONDS = 60     # repeated same-type events from one rider within this gap = one violation
HORIZON = 20           # label = what happens in the rider's next 20 trips
MIN_HISTORY = 10       # cold start: no prediction until a rider has 10 trips
TIERS = ["LOW", "MEDIUM", "HIGH"]
RF_FEATURES = ["trips_so_far", "helmet_rate_all", "alcohol_rate_all", "helmet_rate_10", "alcohol_rate_10",
               "helmet_rate_30", "alcohol_rate_30", "trips_since_helmet", "trips_since_alcohol",
               "night_alcohol_rate", "helmet_trend", "alcohol_trend", "night_trip_share", "is_night", "is_weekend"]
IF_WINDOW = 20
# mostly rider-relative: a consistently risky rider is the RF's job, a rider who suddenly CHANGES is the IF's job
IF_FEATURES = ["helmet_delta", "alcohol_delta", "night_alcohol_delta", "day_alcohol_delta", "alcohol_rate"]

def is_night(ts): return (ts.dt.hour >= 21) | (ts.dt.hour < 5)

def clean_events(ev):
    ev = ev.copy()
    ev["ts"] = pd.to_datetime(ev["timestamp"], format=TS_FMT)
    ev = ev.sort_values(["rider_id", "type", "ts"])
    gap = ev.groupby(["rider_id", "type"])["ts"].diff().dt.total_seconds()
    return ev[gap.isna() | (gap > DEDUP_SECONDS)].reset_index(drop=True)

def trip_flags(trips, ev):
    """per-trip helmet/alcohol violation flags. Uses trip_id if events carry it, else matches by time."""
    t = trips.copy()
    t["start_ts"] = pd.to_datetime(t["start"], format=TS_FMT)
    t["end_ts"] = pd.to_datetime(t["end"], format=TS_FMT)
    if len(ev) and ("trip_id" not in ev or ev["trip_id"].isna().all()):
        ev = pd.merge_asof(ev.sort_values("ts"), t.sort_values("start_ts")[["rider_id", "trip_id", "start_ts", "end_ts"]],
                           left_on="ts", right_on="start_ts", by="rider_id")
        ev = ev[ev["ts"] <= ev["end_ts"]]
    cnt = ev.groupby(["trip_id", "type"]).size().unstack(fill_value=0)
    t["helmet_v"] = t["trip_id"].map(cnt.get("HELMET", pd.Series(dtype=int))).fillna(0).gt(0).astype(int)
    t["alcohol_v"] = t["trip_id"].map(cnt.get("ALCOHOL", pd.Series(dtype=int))).fillna(0).gt(0).astype(int)
    t["night"] = is_night(t["start_ts"]).astype(int)
    return t.sort_values(["rider_id", "start_ts"]).reset_index(drop=True)

def _since(flags):
    out, last = [], None
    for i, f in enumerate(flags):
        out.append(min(i - last, 200) if last is not None else 200)
        if f: last = i
    return out

def rider_features(g, next_trip_time=None):
    """features for each trip using ONLY earlier trips (no leakage). Optionally adds a row for the next trip."""
    g = g.reset_index(drop=True)
    if next_trip_time is not None:
        nxt = {"rider_id": g["rider_id"].iat[0] if len(g) else "", "trip_id": "NEXT", "start_ts": next_trip_time,
               "helmet_v": 0, "alcohol_v": 0, "night": int(next_trip_time.hour >= 21 or next_trip_time.hour < 5)}
        g = pd.concat([g, pd.DataFrame([nxt])], ignore_index=True)
    h, a, nt = g["helmet_v"], g["alcohol_v"], g["night"]
    n = np.arange(len(g))
    f = pd.DataFrame({"rider_id": g["rider_id"], "trip_id": g["trip_id"], "trips_so_far": n})
    f["helmet_rate_all"] = h.cumsum().shift(1).fillna(0) / np.maximum(n, 1)
    f["alcohol_rate_all"] = a.cumsum().shift(1).fillna(0) / np.maximum(n, 1)
    for k in (10, 30):
        f[f"helmet_rate_{k}"] = h.shift(1).rolling(k, min_periods=1).mean().fillna(0)
        f[f"alcohol_rate_{k}"] = a.shift(1).rolling(k, min_periods=1).mean().fillna(0)
    f["trips_since_helmet"] = _since(h)
    f["trips_since_alcohol"] = _since(a)
    f["night_alcohol_rate"] = (a * nt).cumsum().shift(1).fillna(0) / np.maximum(nt.cumsum().shift(1).fillna(0), 1)
    f["helmet_trend"] = f["helmet_rate_10"] - f["helmet_rate_all"]
    f["alcohol_trend"] = f["alcohol_rate_10"] - f["alcohol_rate_all"]
    f["night_trip_share"] = nt.cumsum().shift(1).fillna(0) / np.maximum(n, 1)
    f["is_night"] = nt
    f["is_weekend"] = (g["start_ts"].dt.weekday >= 5).astype(int)
    # label: worst outcome over the next HORIZON trips (including this one). 2=alcohol, 1=helmet only, 0=clean
    fut_a = a[::-1].rolling(HORIZON, min_periods=HORIZON).max()[::-1]
    fut_h = h[::-1].rolling(HORIZON, min_periods=HORIZON).max()[::-1]
    f["label"] = np.where(fut_a == 1, 2, np.where(fut_h == 1, 1, 0))
    f["label_valid"] = fut_a.notna()
    return f

def build_rf_table(t):
    f = pd.concat([rider_features(g) for _, g in t.groupby("rider_id")], ignore_index=True)
    return f[f["label_valid"] & (f["trips_so_far"] >= MIN_HISTORY)].reset_index(drop=True)

def window_features(t):
    """non-overlapping windows of IF_WINDOW trips per rider, compared against the rider's own past"""
    rows = []
    for rid, g in t.groupby("rider_id"):
        g = g.reset_index(drop=True)
        hist = []
        for w in range(len(g) // IF_WINDOW):
            s = g.iloc[w * IF_WINDOW:(w + 1) * IF_WINDOW]
            night, day = s[s["night"] == 1], s[s["night"] == 0]
            cur = {"helmet": s["helmet_v"].mean(), "alcohol": s["alcohol_v"].mean(),
                   "night_alcohol": night["alcohol_v"].mean() if len(night) else 0,
                   "day_alcohol": day["alcohol_v"].mean() if len(day) else 0}
            base = {k: np.mean([hh[k] for hh in hist]) if hist else cur[k] for k in cur}
            row = {"rider_id": rid, "window": w, "alcohol_rate": cur["alcohol"], "helmet_rate": cur["helmet"],
                   "anomaly_truth": int(s["anomaly_truth"].sum() >= 5) if "anomaly_truth" in s else 0}
            row.update({f"{k}_delta": cur[k] - base[k] for k in cur})
            rows.append(row); hist.append(cur)
    return pd.DataFrame(rows)
