# HELIOS-AI - simulated bike-taxi rider population
# Generates trips + raw helmet events in the same shape the ESP32 posts to the backend.
# Everything here is an ASSUMPTION, documented in README. Not real Rapido data.
import numpy as np, pandas as pd, os
from datetime import datetime, timedelta

rng = np.random.default_rng(42)
N_RIDERS, DAYS = 200, 60
START = datetime(2026, 9, 1)
os.makedirs("data", exist_ok=True)

# archetype: (share, helmet prob start, helmet prob end, alcohol prob start, alcohol prob end, night alcohol multiplier)
ARCH = {
    "careful":       (0.40, (0.00, 0.03), None, (0.000, 0.003), None, 1),
    "careless":      (0.25, (0.10, 0.30), None, (0.000, 0.010), None, 1),
    "night_drinker": (0.10, (0.02, 0.10), None, (0.010, 0.030), None, 4),
    "improving":     (0.10, (0.20, 0.30), (0.01, 0.04), (0.010, 0.025), (0.000, 0.003), 2),
    "deteriorating": (0.10, (0.01, 0.04), (0.20, 0.30), (0.000, 0.003), (0.010, 0.025), 2),
    "erratic":       (0.05, (0.05, 0.15), None, (0.005, 0.020), None, 2),
}
SANITIZER_FP = 0.003   # MQ-3 reacts to any ethanol - false alcohol trigger chance per trip
FLAP_PROB = 0.3        # chance a helmet violation produces repeated SAFE/HELMET flapping events

names = list(ARCH)
types = rng.choice(names, N_RIDERS, p=[ARCH[n][0] for n in names])
# ~12% riders get an injected anomaly window (ground truth for Isolation Forest evaluation)
anom_kind = np.where(rng.random(N_RIDERS) < 0.12, rng.choice(["sudden_alcohol", "sensor_fault"], N_RIDERS), "")

trips, events, riders = [], [], []
fmt = lambda d: d.strftime("%d/%m/%Y %H:%M:%S")
for r in range(N_RIDERS):
    rid = f"R{r+1:03d}"
    _, h0, h1, a0, a1, night_mul = ARCH[types[r]]
    ph0 = rng.uniform(*h0); ph1 = rng.uniform(*h1) if h1 else ph0
    pa0 = rng.uniform(*a0); pa1 = rng.uniform(*a1) if a1 else pa0
    night_pref = rng.uniform(0.05, 0.6)        # how much this rider works late shifts
    per_day = rng.integers(3, 8)
    rtrips = []
    for d in range(DAYS):
        day = START + timedelta(days=d)
        for _ in range(rng.poisson(per_day)):
            hour = int(rng.choice([21, 22, 23, 0, 1, 2])) if rng.random() < night_pref else int(rng.integers(6, 21))
            st = day + timedelta(hours=hour, minutes=int(rng.integers(0, 60)))
            rtrips.append(st)
    rtrips.sort()
    n = len(rtrips)
    an_start = rng.integers(n // 3, n - 40) if anom_kind[r] else -1
    an_len = rng.integers(20, 35)
    for i, st in enumerate(rtrips):
        frac = i / max(n - 1, 1)
        ph = ph0 + (ph1 - ph0) * frac
        pa = pa0 + (pa1 - pa0) * frac
        night = st.hour >= 21 or st.hour < 5
        if night: pa *= night_mul
        if st.weekday() >= 5: pa *= 1.5
        anomaly = an_start >= 0 and an_start <= i < an_start + an_len
        if anomaly and anom_kind[r] == "sudden_alcohol" and night: pa = 0.35
        if anomaly and anom_kind[r] == "sudden_alcohol" and not night: pa = 0.08
        dur = int(rng.integers(8, 45))
        en = st + timedelta(minutes=dur)
        tid = f"{rid}-T{i+1:04d}"
        trips.append((rid, tid, fmt(st), fmt(en), int(anomaly)))
        if rng.random() < ph:
            t = st + timedelta(minutes=int(rng.integers(0, dur)))
            events.append((rid, tid, "HELMET", fmt(t)))
            if rng.random() < FLAP_PROB:   # the UNO flapping problem seen on the real dashboard
                for k in range(rng.integers(2, 10)):
                    t += timedelta(seconds=int(rng.integers(1, 4)))
                    events.append((rid, tid, "HELMET", fmt(t)))
        fault = anomaly and anom_kind[r] == "sensor_fault" and rng.random() < 0.6
        if rng.random() < pa or rng.random() < SANITIZER_FP or fault:
            events.append((rid, tid, "ALCOHOL", fmt(st + timedelta(minutes=int(rng.integers(0, 3))))))
    riders.append((rid, types[r], anom_kind[r], n))

pd.DataFrame(trips, columns=["rider_id", "trip_id", "start", "end", "anomaly_truth"]).to_csv("data/trips.csv", index=False)
pd.DataFrame(events, columns=["rider_id", "trip_id", "type", "timestamp"]).to_csv("data/raw_events.csv", index=False)
# truth file is for analysis only - never used as a model feature
pd.DataFrame(riders, columns=["rider_id", "archetype", "injected_anomaly", "n_trips"]).to_csv("data/riders_truth.csv", index=False)
print(f"riders={N_RIDERS} trips={len(trips)} raw_events={len(events)}")
