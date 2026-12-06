# HELIOS-AI backend - receives the ESP32's existing POSTs, scores riders with RF + IF, serves badge/ops pages
# ESP32 firmware is untouched: it already posts {"type","score","timestamp"} to :5000/api/violation
import sqlite3, time, socket, threading, hashlib, random, joblib, pandas as pd
from datetime import datetime
from flask import Flask, request, jsonify, abort, redirect, send_from_directory
from features import clean_events, trip_flags, rider_features, window_features, MIN_HISTORY, TIERS, TS_FMT

DB, DEMO = "helios.db", "R-DEMO"
PORT, DISCOVERY_PORT = 5000, 4210
app = Flask(__name__)
RF = joblib.load("models/rf_risk.joblib")
IF = joblib.load("models/if_anomaly.joblib")
RF["model"].n_jobs = 1; IF["model"].n_jobs = 1   # single-row inference: parallel overhead costs more than it saves
_cache = {}

def db():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row; return c

def init_db():
    c = db()
    c.execute("create table if not exists trips(rider_id text, trip_id text primary key, start text, end text)")
    c.execute("create table if not exists events(rider_id text, trip_id text, type text, timestamp text, received text)")
    c.execute("create index if not exists ti on trips(rider_id)"); c.execute("create index if not exists ei on events(rider_id)")
    if c.execute("select count(*) from trips").fetchone()[0] == 0:   # first run: load the simulated population
        pd.read_csv("data/trips.csv")[["rider_id", "trip_id", "start", "end"]].to_sql("trips", c, if_exists="append", index=False)
        ev = pd.read_csv("data/raw_events.csv"); ev["received"] = ev["timestamp"]
        ev.to_sql("events", c, if_exists="append", index=False)
        c.commit(); c.close()
        # give the live helmet a clean past (a careful simulated rider) so it starts as a Safe captain
        truth = pd.read_csv("data/riders_truth.csv")
        src = truth[(truth.archetype == "careful") & truth.injected_anomaly.isna()].rider_id.iloc[0]
        with app.test_request_context("/api/demo/seed", method="POST", data={"from": src}): seed()
        print("R-DEMO history seeded from", src)
        return
    c.commit(); c.close()

def now(): return datetime.now().strftime(TS_FMT)

def active_trip(c, rid):
    r = c.execute("select trip_id from trips where rider_id=? and end is null", (rid,)).fetchone()
    return r["trip_id"] if r else None

@app.post("/api/violation")
def violation():
    d = request.get_json(force=True, silent=True) or {}
    typ = str(d.get("type", "")).upper()
    if typ not in ("HELMET", "ALCOHOL"): return jsonify(error="type must be HELMET or ALCOHOL"), 400
    rid = d.get("rider_id", DEMO)
    ts = d.get("timestamp", "")
    try:
        if datetime.strptime(ts, TS_FMT).year < 2020: ts = now()   # DS3231 lost its time (01/01/2000) - use server clock
    except ValueError:
        ts = now()
    c = db()
    tid = active_trip(c, rid)
    c.execute("insert into events values(?,?,?,?,?)", (rid, tid, typ, ts, now()))
    c.commit(); c.close(); _cache.pop(rid, None)
    return jsonify(ok=True, rider_id=rid, trip_id=tid, counted=tid is not None)

@app.post("/api/trip/<action>")
def trip(action):
    # in a real platform these come from the Rapido app, not the helmet
    rid = (request.get_json(silent=True) or {}).get("rider_id") or request.form.get("rider_id") or DEMO
    c = db(); tid = active_trip(c, rid)
    if action == "start" and not tid:
        n = c.execute("select count(*) from trips where rider_id=?", (rid,)).fetchone()[0]
        c.execute("insert into trips values(?,?,?,null)", (rid, f"{rid}-L{n+1:04d}", now()))
    elif action == "end" and tid:
        c.execute("update trips set end=? where trip_id=?", (now(), tid))
    c.commit(); tid = active_trip(c, rid); c.close(); _cache.pop(rid, None)
    return redirect("/demo") if request.form else jsonify(ok=True, trip_id=tid)

@app.post("/api/demo/seed")
def seed():
    # copy a simulated rider's history into R-DEMO so the live helmet starts with a realistic past
    src = request.form.get("from", "R001")
    c = db()
    c.execute("delete from trips where rider_id=?", (DEMO,)); c.execute("delete from events where rider_id=?", (DEMO,))
    for r in c.execute("select * from trips where rider_id=?", (src,)).fetchall():
        c.execute("insert into trips values(?,?,?,?)", (DEMO, r["trip_id"].replace(src, DEMO), r["start"], r["end"]))
    for r in c.execute("select * from events where rider_id=?", (src,)).fetchall():
        c.execute("insert into events values(?,?,?,?,?)", (DEMO, r["trip_id"].replace(src, DEMO), r["type"], r["timestamp"], r["received"]))
    c.commit(); c.close(); _cache.pop(DEMO, None)
    return redirect("/demo")

def assess(rid):
    if rid in _cache and time.time() - _cache[rid][0] < 600: return _cache[rid][1]
    c = db()
    trips = pd.read_sql("select * from trips where rider_id=? and end is not null", c, params=(rid,))
    ev = pd.read_sql("select * from events where rider_id=? and trip_id is not null", c, params=(rid,))
    c.close()
    if trips.empty and ev.empty: return None
    ev = clean_events(ev) if len(ev) else ev.assign(ts=pd.Series(dtype="datetime64[ns]"))
    t = trip_flags(trips, ev) if len(trips) else None
    n = 0 if t is None else len(t)
    out = {"rider_id": rid, "trips": n}
    if t is None or n < MIN_HISTORY:
        out.update(tier="NEW", score=None, note=f"needs {MIN_HISTORY} completed trips before a rating")
    else:
        f = rider_features(t, next_trip_time=pd.Timestamp.now()).iloc[[-1]]
        p = RF["model"].predict_proba(f[RF["features"]])[0]
        out.update(tier=TIERS[int(p.argmax())], score=round(100 * (p[0] + 0.5 * p[1])),
                   proba=dict(zip(TIERS, [round(float(x), 3) for x in p])),
                   features={k: round(float(f[k].iat[0]), 3) for k in RF["features"]})
        viol = (t["helmet_v"] | t["alcohol_v"]).values
        out["clean_trips"] = int((viol == 0).sum())
        out["clean_streak"] = int(len(viol) - 1 - max([i for i, v in enumerate(viol) if v], default=-1))
        w = window_features(t)
        w = w[w["window"] > 0]
        if len(w):
            last = w.iloc[[-1]]
            s = IF["model"].score_samples(last[IF["features"]])[0]
            out["anomaly"] = bool(s < IF["model"].offset_)   # same rule as IsolationForest.predict()
            out["anomaly_score"] = round(float(-s), 3)
    out["violations"] = ev.sort_values("ts", ascending=False)[["type", "timestamp", "trip_id"]].head(15).to_dict("records") if len(ev) else []
    _cache[rid] = (time.time(), out)
    return out

@app.get("/api/rider/<rid>")
def api_rider(rid):
    a = assess(rid)
    return jsonify(a) if a else (jsonify(error="unknown rider"), 404)

CSS = """*{box-sizing:border-box;margin:0;padding:0}body{font-family:'Segoe UI',Roboto,Arial,sans-serif;background:#0b1120;color:#e2e8f0;padding:24px}
.wrap{max-width:1000px;margin:auto}h1{font-size:24px;margin-bottom:4px}h1 span{color:#facc15}.sub{color:#94a3b8;font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin:18px 0}
.card{background:#111a2e;border:1px solid #1e293b;border-radius:14px;padding:18px}.card h3{font-size:12px;text-transform:uppercase;letter-spacing:1px;color:#94a3b8;margin-bottom:8px}
.big{font-size:32px;font-weight:700}.badge{display:inline-block;padding:5px 12px;border-radius:20px;font-size:13px;font-weight:700}
.LOW{background:#14532d;color:#86efac}.MEDIUM{background:#78350f;color:#fcd34d}.HIGH{background:#7f1d1d;color:#fca5a5}.NEW{background:#1e293b;color:#cbd5e1}
table{width:100%;border-collapse:collapse;font-size:14px}th{text-align:left;color:#94a3b8;font-size:12px;text-transform:uppercase;padding:9px;border-bottom:1px solid #1e293b}
td{padding:9px;border-bottom:1px solid #1e293b}a{color:#facc15;text-decoration:none}
button{padding:11px 16px;border-radius:10px;border:1px solid #334155;background:#1e293b;color:#e2e8f0;font-weight:600;cursor:pointer;margin-right:8px}
button:hover{border-color:#facc15}select{padding:10px;border-radius:10px;background:#1e293b;color:#e2e8f0;border:1px solid #334155}
.rider{max-width:380px;margin:30px auto;text-align:center}.avatar{width:72px;height:72px;border-radius:50%;background:#1e293b;margin:0 auto 12px;display:flex;align-items:center;justify-content:center;font-size:28px}
.warn{background:#3b1d1d;border:1px solid #7f1d1d;color:#fca5a5;padding:10px 14px;border-radius:10px;margin-top:12px;font-size:14px}"""

def page(title, body, refresh=False):
    r = "<meta http-equiv='refresh' content='5'>" if refresh else ""
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>{r}<title>{title}</title><style>{CSS}</style></head><body><div class='wrap'>{body}</div></body></html>"

@app.get("/ops")
def index():
    c = db(); ids = [r[0] for r in c.execute("select distinct rider_id from trips order by rider_id")]; c.close()
    rows = ""
    for rid in ids:
        a = assess(rid)
        if not a: continue
        flag = "⚠ unusual" if a.get("anomaly") else ""
        rows += f"<tr><td><a href='/ops/{rid}'>{rid}</a></td><td>{profile(rid)['name']}</td><td><span class='badge {a['tier']}'>{a['tier']}</span></td><td>{a['score'] if a['score'] is not None else '-'}</td><td>{a['trips']}</td><td>{a.get('clean_streak','-')}</td><td style='color:#f59e0b'>{flag}</td><td><a href='/rider/{rid}'>badge</a></td></tr>"
    return page("HELIOS-AI Ops", f"<h1>HELIOS-<span>AI</span> Operations</h1><div class='sub'>Platform view &middot; Random Forest risk tier + Isolation Forest behaviour check &middot; <a href='/demo'>live helmet demo</a> &middot; <a href='/'>customer app</a></div><div class='card' style='margin-top:18px'><table><tr><th>Rider</th><th>Captain</th><th>Tier</th><th>Safety score</th><th>Trips</th><th>Clean streak</th><th>Behaviour</th><th></th></tr>{rows}</table></div>")

@app.get("/rider/<rid>")
def badge(rid):
    a = assess(rid) or abort(404)
    if a["tier"] == "NEW":
        inner = f"<span class='badge NEW'>NEW RIDER</span><p class='sub' style='margin-top:12px'>{a['trips']} trips so far &middot; rating after {MIN_HISTORY}</p>"
    else:
        label = {"LOW": "Safe rider", "MEDIUM": "Moderate risk", "HIGH": "High risk"}[a["tier"]]
        inner = f"<div class='big'>{a['score']}</div><div class='sub'>HELIOS safety score</div><div style='margin:14px 0'><span class='badge {a['tier']}'>{label}</span></div><div class='grid' style='margin:0'><div class='card'><h3>Violation-free trips</h3><div class='big'>{a['clean_trips']}</div></div><div class='card'><h3>Current streak</h3><div class='big'>{a['clean_streak']}</div></div></div>"
    body = f"<div class='rider card'><div class='avatar'>🏍</div><h1>Rider {rid}</h1><div class='sub' style='margin-bottom:16px'>Sensor-verified helmet &amp; alcohol record</div>{inner}<p class='sub' style='margin-top:16px'>Based on smart-helmet checks over {a['trips']} trips. Detailed records are visible only to the platform.</p></div>"
    return page(f"Rider {rid}", body)

@app.get("/ops/<rid>")
def ops(rid):
    a = assess(rid) or abort(404)
    proba = "".join(f"<tr><td>{k}</td><td>{v:.1%}</td></tr>" for k, v in a.get("proba", {}).items())
    feats = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in a.get("features", {}).items())
    viol = "".join(f"<tr><td>{v['timestamp']}</td><td><span class='badge {'HIGH' if v['type']=='ALCOHOL' else 'MEDIUM'}'>{v['type']}</span></td><td>{v['trip_id']}</td></tr>" for v in a["violations"]) or "<tr><td colspan=3 class='sub'>No violations</td></tr>"
    warn = f"<div class='warn'>Isolation Forest: last 20 trips look unusual for this rider (score {a['anomaly_score']}). Possible behaviour change or faulty sensor - review before acting.</div>" if a.get("anomaly") else ""
    body = f"""<h1>Rider <span>{rid}</span></h1><div class='sub'><a href='/ops'>&larr; all riders</a> &middot; <a href='/rider/{rid}'>customer badge</a></div>{warn}
<div class='grid'><div class='card'><h3>Risk tier (next 20 trips)</h3><span class='badge {a['tier']}'>{a['tier']}</span></div><div class='card'><h3>Safety score</h3><div class='big'>{a['score'] if a['score'] is not None else '-'}</div><div class='sub'>100 &times; (P(LOW) + &frac12;P(MEDIUM))</div></div>
<div class='card'><h3>Completed trips</h3><div class='big'>{a['trips']}</div></div><div class='card'><h3>Behaviour</h3><div class='big' style='font-size:20px'>{'Unusual' if a.get('anomaly') else 'Normal' if 'anomaly' in a else '-'}</div></div></div>
<div class='grid'><div class='card'><h3>RF class probabilities</h3><table>{proba}</table></div><div class='card'><h3>Model inputs</h3><table>{feats}</table></div></div>
<div class='card'><h3>Recent violations (after de-duplication)</h3><table><tr><th>Time</th><th>Type</th><th>Trip</th></tr>{viol}</table></div>"""
    return page(f"Ops {rid}", body)

@app.get("/demo")
def demo():
    a = assess(DEMO) or {"tier": "NEW", "trips": 0, "score": None, "violations": []}
    c = db(); tid = active_trip(c, DEMO); c.close()
    opts = "".join(f"<option>R{i:03d}</option>" for i in range(1, 201))
    last = "".join(f"<tr><td>{v['timestamp']}</td><td>{v['type']}</td></tr>" for v in a["violations"][:5])
    body = f"""<h1>Live helmet &middot; <span>{DEMO}</span></h1><div class='sub'>The real ESP32 posts here. Trip start/end would come from the ride app. &middot; <a href='/ops'>ops</a> &middot; <a href='/'>customer app</a> &middot; <a href='/captain'>captain app</a> &middot; <a href='/rider/{DEMO}'>customer badge</a> &middot; <a href='/ops/{DEMO}'>details</a></div>
<div class='grid'><div class='card'><h3>Trip</h3><div class='big' style='font-size:20px'>{'In progress' if tid else 'Idle'}</div><div class='sub'>{tid or ''}</div></div>
<div class='card'><h3>Tier</h3><span class='badge {a['tier']}'>{a['tier']}</span></div><div class='card'><h3>Safety score</h3><div class='big'>{a['score'] if a['score'] is not None else '-'}</div></div><div class='card'><h3>Trips</h3><div class='big'>{a['trips']}</div></div></div>
<div class='card'><form method='post' action='/api/trip/start' style='display:inline'><input type='hidden' name='rider_id' value='{DEMO}'><button>Start trip</button></form>
<form method='post' action='/api/trip/end' style='display:inline'><input type='hidden' name='rider_id' value='{DEMO}'><button>End trip</button></form>
<form method='post' action='/api/demo/seed' style='display:inline;margin-left:20px'><select name='from'>{opts}</select> <button>Load history from rider</button></form></div>
<div class='card' style='margin-top:14px'><h3>Latest helmet events</h3><table>{last or "<tr><td class='sub'>none yet</td></tr>"}</table></div>"""
    return page("HELIOS-AI live", body, refresh=True)


# ---------- ride-app layer (customer app, captain app) ----------
FIRST = ["Arun", "Karthik", "Suresh", "Vignesh", "Prakash", "Dinesh", "Manoj", "Rahul", "Ajith", "Bala", "Gokul", "Hari",
         "Imran", "Jagan", "Kumar", "Lokesh", "Madhan", "Naveen", "Pradeep", "Raja", "Sathish", "Tamil", "Udhay", "Vimal",
         "Yuvaraj", "Aravind", "Deepak", "Ganesh", "Mohan", "Senthil", "Vasanth", "Ashok", "Faizal", "Ravi", "Selva", "Joseph"]
BIKES = ["Honda Shine", "Bajaj Pulsar 150", "TVS Apache RTR", "Hero Splendor+", "Honda Activa 6G", "TVS Jupiter",
         "Bajaj Platina", "Hero Glamour", "Suzuki Access", "Yamaha FZ"]

def profile(rid):
    if rid == DEMO:
        return {"id": rid, "name": "Vino A", "bike": "Smart Helmet Unit", "plate": "TN 09 HX 0001", "stars": 4.7, "live": True}
    h = int(hashlib.md5(rid.encode()).hexdigest(), 16)
    n = int(rid[1:]) if rid[1:].isdigit() else h
    # star rating is deliberately unrelated to safety - that's the pitch: stars measure comfort, not behaviour
    return {"id": rid, "name": f"{FIRST[n % len(FIRST)]} {chr(65 + (n * 7) % 26)}", "bike": BIKES[(h >> 16) % len(BIKES)],
            "plate": f"TN {(h >> 20) % 90 + 1:02d} {chr(65 + (h >> 28) % 26)}{chr(65 + (h >> 32) % 26)} {(h >> 36) % 9000 + 1000}",
            "stars": round(4.2 + ((h >> 48) % 8) / 10, 1), "live": False}

def tips(a):
    f, out = a.get("features") or {}, []
    if a.get("tier") == "NEW": return [f"Complete {MIN_HISTORY} trips to get your HELIOS safety score."]
    if f.get("alcohol_rate_30", 0) > 0: out.append("An alcohol alert in your last 30 trips is pulling your score down the most. Every clean trip helps it recover.")
    if f.get("helmet_rate_10", 0) > 0: out.append("You had helmet alerts in your last 10 trips. Keep the helmet strapped on for the whole ride.")
    if f.get("is_night") and f.get("night_alcohol_rate", 0) > 0: out.append("Night rides carry more weight in your score. Ride sober, always.")
    if a.get("clean_streak", 0) >= 10: out.append(f"{a['clean_streak']} violation-free trips in a row. Keep it going.")
    if not out: out.append("Clean record recently. Recent trips count the most, so keep it up.")
    return out

def summary(rid):
    a = assess(rid)
    if not a: return None
    s = {**profile(rid), **{k: a.get(k) for k in ("tier", "score", "trips", "clean_trips", "clean_streak", "anomaly")}}
    return s

def secs_since(ts):
    try: return (datetime.now() - datetime.strptime(ts, TS_FMT)).total_seconds()
    except (TypeError, ValueError): return None

def live_state(rid, window_helmet=15, window_alcohol=60):
    """helmet only reports violations, so 'helmet OK' = no helmet alert in the last few seconds"""
    c = db()
    lh = c.execute("select received from events where rider_id=? and type='HELMET' order by rowid desc limit 1", (rid,)).fetchone()
    la = c.execute("select received from events where rider_id=? and type='ALCOHOL' order by rowid desc limit 1", (rid,)).fetchone()
    tr = c.execute("select trip_id, start from trips where rider_id=? and end is null", (rid,)).fetchone()
    cnt = {"HELMET": 0, "ALCOHOL": 0}
    if tr:
        ev = pd.read_sql("select * from events where trip_id=?", c, params=(tr["trip_id"],))
        if len(ev):
            for k, v in clean_events(ev)["type"].value_counts().items(): cnt[k] = int(v)
    c.close()
    sh, sa = secs_since(lh["received"]) if lh else None, secs_since(la["received"]) if la else None
    return {"rider_id": rid, "trip_id": tr["trip_id"] if tr else None, "trip_start": tr["start"] if tr else None,
            "helmet_ok": sh is None or sh > window_helmet, "alcohol_ok": sa is None or sa > window_alcohol,
            "last_helmet_alert_s": None if sh is None else round(sh), "last_alcohol_alert_s": None if sa is None else round(sa),
            "trip_helmet_events": cnt["HELMET"], "trip_alcohol_events": cnt["ALCOHOL"], "server_time": now()}

@app.get("/api/captains")
def captains():
    c = db(); ids = [r[0] for r in c.execute("select distinct rider_id from trips where rider_id != ?", (DEMO,))]; c.close()
    pick = random.Random(int(time.time() // 300)).sample(ids, min(9, len(ids)))   # "nearby" set changes every 5 min
    out = []
    for i, rid in enumerate([DEMO] + pick):
        s = summary(rid)
        if not s: continue
        r = random.Random(rid + str(int(time.time() // 300)))
        s["eta"] = 2 if rid == DEMO else r.randint(2, 9)
        s["fare"] = 54 + r.randint(-4, 6)
        s["x"], s["y"] = r.uniform(0.12, 0.88), r.uniform(0.18, 0.82)
        s.pop("anomaly", None)   # customers never see anomaly flags - those go to platform review
        out.append(s)
    return jsonify(out)

@app.get("/api/captain/<rid>")
def captain(rid):
    a = assess(rid)
    if not a: return jsonify(error="unknown captain"), 404
    return jsonify({**profile(rid), **{k: v for k, v in a.items() if k != "features"}, "tips": tips(a)})

@app.get("/api/live/<rid>")
def live(rid):
    return jsonify(live_state(rid))

@app.get("/api/fitcheck/<rid>")
def fitcheck(rid):
    if rid != DEMO:   # simulated captains have no physical helmet
        return jsonify(helmet_ok=True, alcohol_ok=True, passed=True, simulated=True)
    s = live_state(rid, window_helmet=20, window_alcohol=120)
    return jsonify(helmet_ok=s["helmet_ok"], alcohol_ok=s["alcohol_ok"], passed=s["helmet_ok"] and s["alcohol_ok"], simulated=False)

@app.get("/")
def customer_app(): return send_from_directory("static", "app.html")

@app.get("/favicon.ico")
def favicon():
    svg = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'><circle cx='32' cy='32' r='30' fill='#111214'/><text x='32' y='42' font-size='30' text-anchor='middle' font-family='Arial' font-weight='bold' fill='#FFD60A'>H</text></svg>"
    return app.response_class(svg, mimetype="image/svg+xml")

@app.get("/captain")
def captain_app(): return send_from_directory("static", "captain.html")

def announce():
    # phone hotspot changes the subnet every time, so tell the ESP32 where we are every 2 s (UDP broadcast)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    msg = f"HELIOS-AI:{PORT}".encode()
    while True:
        targets = {"255.255.255.255"}
        try:
            for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                ip = a[4][0]
                if not ip.startswith("127."): targets.add(ip.rsplit(".", 1)[0] + ".255")
        except OSError:
            pass
        for t in targets:
            try: s.sendto(msg, (t, DISCOVERY_PORT))
            except OSError: pass
        time.sleep(2)

if __name__ == "__main__":
    init_db()
    threading.Thread(target=announce, daemon=True).start()
    # warm the cache in the background so the ops page opens fast
    c = db(); ids = [r[0] for r in c.execute("select distinct rider_id from trips")]; c.close()
    threading.Thread(target=lambda: [assess(r) for r in ids], daemon=True).start()
    app.run(host="0.0.0.0", port=PORT)
