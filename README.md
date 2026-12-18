# 🔥 HVAC Forecasting System with Duration & Clustering Optimization (Blue Star R&D)

This project implements a robust machine learning system to forecast personalized HVAC (Air Conditioning) usage patterns including temperature setpoint, duration, fan speed, and mode for each user using synthetic minute-level data.

Developed during my internship at **Blue Star India's R&D Division**, this project also includes scalable **user clustering using K-Means** to allow grouped behavioral modeling for production-scale deployment.

## 💡 What it does

- 📈 **Synthetic event data:** per-user setpoints built from 5 cycles (about 1 day up to about 1 year), plus random ON/OFF events and durations.
- 🧠 **Setpoint forecasting:** Random Forest / XGBoost on leak-free lag and calendar features, plus harmonic regression for multi-week horizons.
- ⏱️ **Duration and fan-speed prediction**, scored against simple baselines.
- 🔁 **Cycle detection:** a Lomb–Scargle periodogram on the real (unevenly spaced) event times.
- 🔍 **K-Means clustering** (exploratory, see Known limitations).

## 📊 Phase 0: honest evaluation

The first version leaked the target through rolling features that included the current event. `phase0_evaluation.ipynb` re-runs everything without leakage, with baselines, 5-fold rolling-origin evaluation, and a ground-truth *oracle* (the data is synthetic, so the best possible error is known).

| | First version | Honest result | Best possible |
|---|---|---|---|
| Setpoint MAE, 1 event ahead | 0.23 °C | 0.64 °C (persistence 0.90) | 0.14 °C |
| Duration MAE | ~13 min | ~127 min (median baseline 124) | 121 min |
| Setpoint MAE, weeks ahead | 7.0 °C (MLSF) | 1.1–1.7 °C (harmonic regression) | 0.14 °C |
| Planted cycles recovered | — | 25/25 (Lomb–Scargle) vs 4/25 (ACF) | 25/25 |

Duration can't be predicted beyond its distribution because the generator draws it at random. That is the correct result.

### Known limitations
- `clustering_kmeans.ipynb` clusters independent synthetic rows, not users, and selecting k by silhouette over 2–160 mostly reflects the 36 category combinations. It needs per-user behaviour profiles to be meaningful.
- Fan speed and mode come from the same rule in the generator, so they are one label.

## 🧪 Notebooks Included

| Notebook | Description |
|----------|-------------|
| `work.ipynb` | Original end-to-end pipeline (leakage and RMSE fixed in Phase 0) |
| `phase0_evaluation.ipynb` | Honest evaluation: baselines, rolling-origin CV, oracle floor, cycle recovery, horizons |
| `clustering_kmeans.ipynb` | Exploratory K-Means with silhouette & PCA (see Known limitations) |

## ⚙️ Tech Stack

Python · Pandas · Scikit-learn · XGBoost · Statsmodels · SciPy · Plotly

Reusable code is in `hvac/` (generator, features, evaluation, periods), with tests in `tests/`.

## 🚀 How to Run

```bash
git clone https://github.com/Diamonse/HVAC-Forecasting-System-with-Duration-Clustering-Optimization.git
cd HVAC-Forecasting-System-with-Duration-Clustering-Optimization
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                  # leakage and correctness checks
jupyter notebook phase0_evaluation.ipynb
```

On macOS, XGBoost needs OpenMP: `brew install libomp`.

## ✍️ Author

**Aryan Dixit**   
Mathematical Sciences Major @ NTU Singapore

## 📄 License

MIT License
