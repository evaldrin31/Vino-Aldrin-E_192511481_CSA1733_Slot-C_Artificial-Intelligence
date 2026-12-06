# HELIOS-AI — rider trust layer for bike-taxi platforms

**Capstone project · CSA17 Artificial Intelligence · Vino Aldrin E (192511481) · Course faculty: Dr. Saraswathi S**

*Edge-Based Multi-Sensor Fusion Using Random Forest Classification and Isolation Forest Anomaly Detection for Real-Time Rider Risk Prediction*

| Folder / file | What it is |
|---|---|
| `simulate.py` | builds the simulated rider population (200 riders × 60 days) into `data/` |
| `features.py` | event cleaning, trip mapping, leak-free history features, labels |
| `train_rf.py` | Random Forest risk-tier model, baselines, metrics → `results/` |
| `train_if.py` | Isolation Forest behaviour-change detector, metrics → `results/` |
| `compare_models.py` | runs 9 classifiers and 6 anomaly detectors on the same split → `results/model_comparison.json` |
| `app.py`, `static/` | Flask backend + customer, captain and ops web apps |
| `firmware/` | ESP32 sketch (sends violations, finds the backend by UDP broadcast) |
| `results/` | metrics JSON and charts used in the presentation |
| `presentation/` | capstone presentation (.pptx and .pdf) |


A smart helmet logs helmet and alcohol violations on every trip. A Random Forest turns each rider's
history into a risk tier, and an Isolation Forest flags riders whose behaviour suddenly changes.
The customer sees a safety badge before accepting the ride. Only the platform sees the detailed log.

**No firmware changes.** The ESP32 already POSTs `{"type","score","timestamp"}` to `:5000/api/violation`,
and this backend listens on that same endpoint.

## Run

```
pip install -r requirements.txt
python simulate.py      # simulated rider population -> data/
python train_rf.py      # Random Forest + metrics -> models/, results/
python train_if.py      # Isolation Forest + metrics
python compare_models.py  # optional: other algorithms on the same data (about 3 min)
python app.py           # backend on port 5000
```

The ESP32 finds the laptop on its own: `app.py` broadcasts its address on UDP port 4210 every 2 s
(flash `firmware/helios_ai_esp32_autodiscover/helios_ai_esp32_autodiscover.ino`). Allow Python through the Windows firewall on **Private and Public** networks.

| Page | What it is |
|---|---|
| `/` | **Customer app (HELIOS Ride)**: find captains, see HELIOS scores, pre-ride fit check, live ride with helmet/alcohol alerts |
| `/captain` | **Captain app**: own score, Go online fit-to-ride check, live helmet status, tips, own safety log |
| `/ops` | Platform ops console: every captain's tier, score, streak, anomaly flag |
| `/ops/<id>` | Platform detail: RF probabilities, model inputs, cleaned violation log |
| `/demo` | Presenter controls: start/end trip manually, load a different past history into the live captain |
| `/api/...` | JSON: `captains`, `captain/<id>`, `live/<id>`, `fitcheck/<id>`, `rider/<id>`, `violation`, `trip/start`, `trip/end` |

On first run the live helmet (`R-DEMO`, shown as "Vino A" with a red LIVE tag) gets a clean history copied from a
careful simulated rider, so it starts as a Safe captain. Delete `helios.db` to reset everything.

### Demo script (about 3 minutes)
1. Customer app → **Find captains**. Point out that star ratings and HELIOS scores don't agree (comfort vs behaviour), and that safety-first hides high-risk captains.
2. Tap the **LIVE** captain → profile → **Book**. The pre-ride check reads the real helmet and passes.
3. **Start ride**. Take the helmet off: within about 2 s the customer gets a red alert with SOS. Put it back and it clears.
4. **End ride**. The arrival screen shows the safety events, and the captain's HELIOS score drops (the model re-scores straight away).
5. Take the helmet off and book again: the pre-ride check **fails** and the ride is not confirmed.
6. Open `/captain`: same score from the captain's side, with tips; **Go online** is blocked while the helmet alert is active.
7. Open `/ops`: the platform view, with the anomaly column fed by the Isolation Forest.

### Real map and place search (needs internet on the laptop)
- Map: OpenStreetMap data with CARTO tiles (falls back to standard OSM tiles). Leaflet is bundled in `static/leaflet`, so no CDN is needed.
- Search: type any place, area or address. It uses Photon (OpenStreetMap search), biased to the pickup area, with Nominatim as backup. Indian results are listed first.
- Route: real road route, distance and time from the public OSRM server. Fare = ₹25 + ₹7/km (our own demo formula).
- Pickup defaults to SIMATS, Thandalam. Tap the pickup box to search another place or use the device's location.
- Without internet the app keeps working: the typed destination is placed about 4 km away with a dashed straight-line route marked "approx".
- These are free public services meant for light use. Fine for a demo, not for production traffic.

### How live status works
The helmet only reports violations (no heartbeat), so "helmet on" means no helmet alert in the last 15 s,
and "alcohol clear" means no alcohol alert in the last 60 s. The pre-ride check uses 20 s / 120 s.
Captain names, bikes, plates, star ratings, ETAs and fares for simulated captains are made-up demo data.

## Pipeline

```
ESP32 POST /api/violation ──► SQLite (events, trips)
                                   │
                    clean: merge repeats < 60 s apart (fixes the UNO SAFE/HELMET flapping)
                                   │
                    per-trip flags: helmet_v, alcohol_v
                    ┌──────────────┴──────────────┐
         history features (past trips only)   20-trip windows vs the rider's own past
                    │                              │
             Random Forest                   Isolation Forest
       LOW / MEDIUM / HIGH (next 20 trips)    normal / unusual
                    └──────────────┬──────────────┘
                 customer badge + ops alert (no automatic action on the vehicle)
```

### Random Forest — what it predicts
**Target:** the worst thing the rider does in their **next 20 trips**: alcohol → HIGH, helmet only → MEDIUM, clean → LOW.
It does not copy a score we calculated ourselves; it predicts the future from the past.

**Features** (only from trips *before* the current one): trips so far; helmet and alcohol rates over all trips,
the last 10 and the last 30; trips since the last helmet and last alcohol violation; night alcohol rate;
recent-vs-overall trend; night trip share; whether the current trip is at night or on a weekend.

**Safety score** = 100 × (P(LOW) + ½·P(MEDIUM)) from the forest's class probabilities, i.e. expected safety. The tier is the most likely class.

**Leakage control:** train/test are split by rider (test riders are never seen in training),
and evaluation uses 5-fold grouped CV. There are no predictions before 10 trips (cold start).

### Isolation Forest — what it catches
Each 20-trip window is compared with the same rider's earlier windows (deltas for helmet, alcohol, night alcohol,
daytime alcohol). A rider who is consistently risky is the RF's job. The IF catches a rider who suddenly
*changes*, or a sensor that starts misfiring. It's trained unsupervised; the truth labels are used only for evaluation.

## Results — on SIMULATED data (state this every time)

Random Forest, 50 held-out riders (13,949 predictions):

| | macro-F1 | accuracy |
|---|---|---|
| Random Forest | **0.624** | 0.64 |
| Hand-written rule baseline | 0.488 | — |
| Majority-class baseline | 0.207 | — |
| 5-fold grouped CV | 0.601 ± 0.026 | — |

Per class F1: LOW 0.74, MEDIUM 0.66, HIGH 0.48. HIGH is hardest because alcohol events are rare and random.
Top features and the confusion matrix are in `results/`.

Isolation Forest, out-of-fold over all 200 riders (2,761 windows, 43 truly anomalous):
ROC-AUC **0.93**, recall 0.63, precision 0.35. It caught **100% of sensor-fault windows** and 47% of sudden-drinking windows.
Most false positives are night drinkers, whose alcohol events come in bursts. Flags therefore go to human review, not automatic action.

## What is simulated (`simulate.py`)

200 riders, 60 days, about 61k trips. Each rider has a hidden behaviour type: careful, careless, night drinker,
improving, deteriorating or erratic. The probabilities, night and weekend effects, MQ-3 sanitiser false positives (0.3%/trip),
helmet flapping (30% of violations) and the injected anomalies are all **assumptions written in the code**.
`riders_truth.csv` is used only for analysis and never as a model input.

The models learn patterns we put into the simulator. That's fine for showing the method works.
**It is not evidence about real Rapido riders.** Real validation needs real fleet data.

## Known limitations (be upfront in the viva)
- The firmware only sends violations, never "all OK" heartbeats. A disconnected or tampered helmet looks
  the same as a perfect rider. The fix needs a periodic heartbeat from the ESP32, which is a firmware change and is left out on purpose.
- Trip start/end comes from the ride app. For the demo it's buttons on `/demo`.
- The MQ-3 can't tell beer from hand sanitiser. A repeat test before counting an alcohol event would help (firmware).
- Inference runs on the local laptop backend, not the ESP32. "Edge" = local, no cloud. Putting the RF itself on the
  ESP32 (e.g. converting it with micromlgen) is possible later but needs a firmware change.
- One physical helmet = one rider. The population is simulated.

## Syllabus mapping (CSA17)
- Unit IV, Learning from observation / Statistical learning methods → Random Forest (an ensemble of decision trees — decision trees are named in Unit IV) and Isolation Forest, both selected by us; neither is named in the syllabus.
- Unit V, Edge AI Systems → local, no-cloud inference next to the device. Full on-device inference is future work.
- Unit V, Intelligent systems / Explanation → the ops page shows the model inputs and class probabilities behind every tier.


## Why Random Forest and Isolation Forest? (`compare_models.py`)

Every model gets the same rider-grouped split (150 training riders, 50 unseen test riders, 13,949 test rows).

| Classifier | Macro-F1 (test) | Grouped 5-fold CV |
|---|---|---|
| Compact Random Forest (25 trees, depth 6) | 0.643 | 0.605 ± 0.033 |
| Logistic Regression | 0.642 | 0.617 ± 0.032 |
| XGBoost (class-balanced, depth 2) | 0.639 | – |
| SVM, RBF kernel (12,000-row sample) | 0.625 | – |
| **Random Forest (deployed, 200 trees)** | **0.624** | **0.601 ± 0.026** |
| Gaussian Naive Bayes | 0.621 | – |
| KNN (k = 15) | 0.552 | – |
| MLP neural network | 0.539 | 0.546 ± 0.032 |
| Single decision tree | 0.530 | – |
| Hand-written rule / majority class | 0.488 / 0.207 | – |

RF, Logistic Regression and XGBoost tie within the CV spread on this simulated data. RF is kept because it learns feature interactions
without hand-made crosses, gives class probabilities for the safety score and feature importances for explanations, needs no scaling,
and its compact version (≈2,300 tree nodes) fits on the ESP32. Logistic Regression stays as the baseline to re-check on real riders.

| Anomaly detector | ROC-AUC | Recall | Precision | F1 | Windows flagged |
|---|---|---|---|---|---|
| **Isolation Forest** | **0.934** | 0.63 | 0.35 | **0.45** | 78 |
| Elliptic Envelope | 0.926 | 0.44 | 0.22 | 0.30 | 85 |
| 3-sigma threshold rule | 0.904 | 0.63 | 0.22 | 0.33 | 122 |
| Autoencoder (MLP) | 0.864 | 0.26 | 0.13 | 0.18 | 83 |
| Local Outlier Factor | 0.838 | 0.28 | 0.13 | 0.17 | 96 |
| One-Class SVM | 0.676 | 0.54 | 0.09 | 0.15 | 270 |

All numbers are on simulated riders; a real-rider pilot is future work.
