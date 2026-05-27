<div align="center">

# 🏥 ClearWait
### Clinic Wait-Time Predictor

**Predicting urgent care wait times using machine learning**

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-green?style=flat-square&logo=fastapi)
![R²](https://img.shields.io/badge/R²-0.862-brightgreen?style=flat-square)
![MAE](https://img.shields.io/badge/MAE-10.2_min-yellow?style=flat-square)

</div>

---

## 📌 Problem

Patients waste hours in urgent care clinics because staff cannot forecast patient load.
This project builds an end-to-end ML pipeline that predicts wait times from operational
signals — helping clinics reduce crowding and helping patients plan better.

---

## 🎯 Results

| Metric | Value |
|---|---|
| Mean Absolute Error | **10.2 min** |
| R² Score | **0.862** |
| Within 10 min accuracy | **66.7%** |
| Within 15 min accuracy | **78.8%** |
| Training samples | 45,132 visits |

---

## 🗂️ Project Structure

```
clearwait/
│
├── 📊 Data
│   └── urgent_care_wait_times_2024.csv   # 55,815 synthetic patient visits
│
├── 📓 Notebooks
│   ├── clinic_eda.ipynb                  # Exploratory data analysis
│   └── clinic_model_training.ipynb       # Feature engineering + model training
│
├── 🤖 Model Artifacts
│   ├── wait_time_model.pkl               # Trained XGBoost model
│   ├── feature_list.json                 # Feature names (17 features)
│   └── model_metrics.json                # Evaluation metrics
│
├── 🚀 API
│   ├── main.py                           # FastAPI backend (6 endpoints)
│   ├── requirements.txt
│   └── test_api.py                       # Endpoint test suite
│
├── 🖥️ Frontend
│   └── dashboard.html                    # Staff + patient dashboard
│
└── 🐳 Deployment
    ├── Dockerfile
    ├── docker-compose.yml
    ├── nginx.conf
    └── DEPLOYMENT.md
```

---

## 🔬 Approach

### 1 — Dataset
Synthetic 1-year urgent care dataset (55,815 visits) with realistic patterns:
- Poisson-distributed walk-in arrivals weighted by hour/day/season
- Doctor shift schedules with random absences
- Priority queue jumps for high-urgency patients
- Holiday spikes, winter surges, outlier patients

### 2 — EDA
Key findings from exploratory analysis:
- `queue_depth_on_arrival` — strongest predictor (corr **0.863**)
- Wait time is **right-skewed** → log-transform applied before training
- Weekend avg **2× weekday** (58.5 vs 29.8 min)
- Peak hour: **6 PM** (62 min avg) — worst combo: Saturday evenings

### 3 — Feature Engineering
| Feature | Technique |
|---|---|
| `hour_of_day`, `day_of_week` | Cyclical sin/cos encoding |
| `queue_per_doctor` | Supply/demand ratio |
| `weekend_hour` | Interaction feature |
| `wait_time_min` | Log(1+x) transform |

### 4 — Model
**XGBoost Regressor** with early stopping, trained on chronological split
(Jan–Oct train, Nov–Dec test) to simulate real deployment.

```python
model = xgb.XGBRegressor(
    n_estimators=500, learning_rate=0.05,
    max_depth=6, subsample=0.8,
    early_stopping_rounds=30
)
```

### 5 — API
FastAPI backend with 6 endpoints:

| Endpoint | Description |
|---|---|
| `GET /health` | Model status + metrics |
| `POST /predict` | Single patient wait prediction |
| `POST /predict/bulk` | Up to 50 patients at once |
| `GET /forecast` | Hourly forecast for a given day |
| `GET /model/info` | Feature list + training details |
| `GET /docs` | Auto Swagger UI |

### 6 — Dashboard
Two-sided web dashboard (`dashboard.html`):
- **Staff view** — live metrics, hourly bar chart forecast, queue list, surge alerts
- **Patient view** — department selector, wait ring, best-times list
- **Live predict** — form input → real API call → prediction with confidence range

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/clearwait.git
cd clearwait

# 2. Install
pip install -r requirements.txt

# 3. Start API
uvicorn main:app --reload

# 4. Open dashboard
open dashboard.html       # or just double-click it

# 5. API docs
open http://localhost:8000/docs
```

---

## 📡 API Example

```python
import requests

response = requests.post("http://localhost:8000/predict", json={
    "queue_depth": 12,
    "doctors_available": 5,
    "hour_of_day": 18,
    "day_of_week": 5,
    "month": 1,
    "is_weekend": True,
    "is_holiday": False,
    "is_booked": False,
    "urgency": "medium",
    "hourly_load_factor": 1.9,
    "month_season_factor": 1.4
})

print(response.json())
# {
#   "predicted_wait_min": 48.4,
#   "confidence_range_low": 31.1,
#   "confidence_range_high": 65.7,
#   "load_level": "high",
#   "recommendation": "Busy period. Consider arriving after 30 min or calling ahead."
# }
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Data & EDA | Python, Pandas, NumPy, Seaborn, Matplotlib |
| Modelling | XGBoost, Scikit-learn |
| API | FastAPI, Uvicorn, Pydantic |
| Frontend | HTML, CSS, Vanilla JS |
| Deployment | Docker, Docker Compose, Nginx |

---

## 📈 Feature Importance

Top features by permutation importance:

1. `queue_depth_on_arrival` — most powerful by far
2. `queue_per_doctor` — supply/demand ratio
3. `hourly_load_factor` — busyness of the hour
4. `hour_sin / hour_cos` — cyclical time encoding
5. `is_weekend` — weekend surge flag

---

## 🗺️ Roadmap

- [ ] Real clinic data integration
- [ ] Retrain pipeline (weekly cron)
- [ ] SMS / push notifications for patients
- [ ] Multi-clinic support
- [ ] SHAP explainability plots

---

## 📄 License

MIT — free to use, modify, and distribute.
