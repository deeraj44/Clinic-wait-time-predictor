"""
API test suite — run after starting the server:
    uvicorn main:app --reload
    python test_api.py
"""
import requests, json

BASE = "http://127.0.0.1:8000"

def sep(title): print(f"\n{'─'*50}\n{title}\n{'─'*50}")

# 1. Health
sep("GET /health")
r = requests.get(f"{BASE}/health")
print(json.dumps(r.json(), indent=2))

# 2. Single prediction — busy Saturday evening
sep("POST /predict  (busy Saturday evening)")
payload = {
    "queue_depth": 14, "doctors_available": 4,
    "hour_of_day": 19, "day_of_week": 5, "month": 1,
    "is_weekend": True, "is_holiday": False, "is_booked": False,
    "urgency": "medium", "hourly_load_factor": 1.7, "month_season_factor": 1.4
}
r = requests.post(f"{BASE}/predict", json=payload)
print(json.dumps(r.json(), indent=2))

# 3. Quiet Monday morning
sep("POST /predict  (quiet Monday morning)")
payload = {
    "queue_depth": 1, "doctors_available": 7,
    "hour_of_day": 8, "day_of_week": 0, "month": 6,
    "is_weekend": False, "is_holiday": False, "is_booked": True,
    "urgency": "low", "hourly_load_factor": 0.8, "month_season_factor": 0.85
}
r = requests.post(f"{BASE}/predict", json=payload)
print(json.dumps(r.json(), indent=2))

# 4. High urgency — priority patient
sep("POST /predict  (urgent patient)")
payload = {
    "queue_depth": 10, "doctors_available": 5,
    "hour_of_day": 15, "day_of_week": 2, "month": 3,
    "is_weekend": False, "is_holiday": False, "is_booked": False,
    "urgency": "high", "hourly_load_factor": 1.6, "month_season_factor": 1.1
}
r = requests.post(f"{BASE}/predict", json=payload)
print(json.dumps(r.json(), indent=2))

# 5. Bulk prediction
sep("POST /predict/bulk  (3 patients)")
bulk = {"requests": [
    {"queue_depth":2,  "doctors_available":6, "hour_of_day":9,  "day_of_week":1, "month":5,
     "is_weekend":False,"is_holiday":False,"is_booked":True, "urgency":"low","hourly_load_factor":1.2,"month_season_factor":0.9},
    {"queue_depth":18, "doctors_available":4, "hour_of_day":18, "day_of_week":6, "month":12,
     "is_weekend":True, "is_holiday":False,"is_booked":False,"urgency":"medium","hourly_load_factor":1.9,"month_season_factor":1.3},
    {"queue_depth":5,  "doctors_available":8, "hour_of_day":11, "day_of_week":3, "month":7,
     "is_weekend":False,"is_holiday":True, "is_booked":False,"urgency":"high","hourly_load_factor":1.5,"month_season_factor":0.85},
]}
r = requests.post(f"{BASE}/predict/bulk", json=bulk)
data = r.json()
for i, p in enumerate(data["predictions"]):
    print(f"  Patient {i+1}: {p['predicted_wait_min']} min  [{p['load_level']}]  — {p['recommendation']}")

# 6. Forecast — Saturday in January
sep("GET /forecast  (Saturday, January)")
r = requests.get(f"{BASE}/forecast", params={"day_of_week":5,"month":1,"doctors":5})
data = r.json()
print(f"Best time : {data['best_time']}")
print(f"Worst time: {data['worst_time']}")
print("\nHour-by-hour:")
for h in data["hourly_forecast"]:
    bar = "█" * int(h["predicted_wait_min"] / 5)
    print(f"  {h['hour']:02d}:00  {h['predicted_wait_min']:5.1f} min  {bar}")

# 7. Model info
sep("GET /model/info")
r = requests.get(f"{BASE}/model/info")
info = r.json()
print(f"Model   : {info['model']}")
print(f"MAE     : {info['metrics']['mae']} min")
print(f"R²      : {info['metrics']['r2']}")
print(f"Features: {len(info['features'])}")
