"""
Clinic Wait-Time Predictor — FastAPI Backend
Step 4: REST API wrapping the XGBoost model
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import Literal
import numpy as np
import pandas as pd
import pickle
import json
import os
from datetime import datetime

# ── Load model artifacts ───────────────────────────────────────────────────
BASE = os.path.dirname(__file__)

with open(os.path.join(BASE, "wait_time_model.pkl"), "rb") as f:
    MODEL = pickle.load(f)

with open(os.path.join(BASE, "feature_list.json")) as f:
    FEATURES = json.load(f)

with open(os.path.join(BASE, "model_metrics.json")) as f:
    METRICS = json.load(f)

URGENCY_MAP = {"low": 0, "medium": 1, "high": 2}

# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Clinic Wait-Time Predictor API",
    description="XGBoost model predicting urgent care wait times in minutes.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Schemas ────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    queue_depth:        int   = Field(..., ge=0, le=100,  description="Patients currently waiting")
    doctors_available:  int   = Field(..., ge=1, le=20,   description="Doctors on duty right now")
    hour_of_day:        int   = Field(..., ge=0, le=23,   description="Current hour (0-23)")
    day_of_week:        int   = Field(..., ge=0, le=6,    description="0=Mon … 6=Sun")
    month:              int   = Field(..., ge=1, le=12,   description="Current month (1-12)")
    is_weekend:         bool  = Field(...,                description="Is today Saturday or Sunday?")
    is_holiday:         bool  = Field(False,              description="Is today a public holiday?")
    is_booked:          bool  = Field(False,              description="Is patient booked (vs walk-in)?")
    urgency:            Literal["low","medium","high"] = Field("low", description="Triage urgency level")
    hourly_load_factor: float = Field(1.0, ge=0.1, le=3.0, description="Relative busyness this hour (1.0=normal)")
    month_season_factor:float = Field(1.0, ge=0.5, le=2.0, description="Seasonal load factor (1.0=normal)")

    class Config:
        json_schema_extra = {
            "example": {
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
            }
        }

    @validator("day_of_week")
    def weekend_consistent(cls, v, values):
        if "is_weekend" in values:
            expected = v >= 5
            if expected != values["is_weekend"]:
                raise ValueError(
                    f"day_of_week={v} implies is_weekend={expected}, but got {values['is_weekend']}"
                )
        return v


class PredictResponse(BaseModel):
    predicted_wait_min:  float
    confidence_range_low:  float
    confidence_range_high: float
    load_level:          Literal["low","moderate","high","critical"]
    recommendation:      str
    model_version:       str = "1.0.0"
    timestamp:           str


class BulkRequest(BaseModel):
    requests: list[PredictRequest] = Field(..., max_items=50)


class HealthResponse(BaseModel):
    status:      str
    model_mae:   float
    model_r2:    float
    features:    int
    uptime_since:str


# ── Feature builder ────────────────────────────────────────────────────────
def build_features(req: PredictRequest) -> pd.DataFrame:
    h  = req.hour_of_day
    dw = req.day_of_week
    mo = req.month - 1   # 0-indexed for cyclical

    bucket = 2 if h in range(17, 21) else 1 if h in range(10, 17) else 0

    row = {
        "queue_depth_on_arrival": req.queue_depth,
        "doctors_available":      req.doctors_available,
        "queue_per_doctor":       req.queue_depth / max(req.doctors_available, 1),
        "hour_sin":   np.sin(2 * np.pi * h  / 24),
        "hour_cos":   np.cos(2 * np.pi * h  / 24),
        "dow_sin":    np.sin(2 * np.pi * dw / 7),
        "dow_cos":    np.cos(2 * np.pi * dw / 7),
        "month_sin":  np.sin(2 * np.pi * mo / 12),
        "month_cos":  np.cos(2 * np.pi * mo / 12),
        "hour_bucket":    bucket,
        "weekend_hour":   int(req.is_weekend) * h,
        "is_weekend":     int(req.is_weekend),
        "is_holiday":     int(req.is_holiday),
        "is_booked":      int(req.is_booked),
        "urgency_ord":    URGENCY_MAP[req.urgency],
        "hourly_load_factor":  req.hourly_load_factor,
        "month_season_factor": req.month_season_factor,
    }
    return pd.DataFrame([row])[FEATURES]


def load_label(minutes: float) -> str:
    if minutes < 15:   return "low"
    if minutes < 35:   return "moderate"
    if minutes < 60:   return "high"
    return "critical"


def recommendation(minutes: float, urgency: str) -> str:
    if urgency == "high":
        return "Patient triaged as urgent — being prioritised."
    if minutes < 15:
        return "Clinic is quiet. Come in now for minimal wait."
    if minutes < 35:
        return "Moderate wait. Good time to visit."
    if minutes < 60:
        return "Busy period. Consider arriving after 30 min or calling ahead."
    return "Very busy. Recommend waiting 1 hr or visiting another facility if non-urgent."


# ── Routes ─────────────────────────────────────────────────────────────────
@app.get("/", tags=["Info"])
def root():
    return {
        "name": "Clinic Wait-Time Predictor API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
        "bulk": "/predict/bulk",
        "forecast": "/forecast",
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
def health():
    return HealthResponse(
        status      = "ok",
        model_mae   = METRICS["mae"],
        model_r2    = METRICS["r2"],
        features    = len(FEATURES),
        uptime_since= datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(req: PredictRequest):
    """
    Predict wait time for a single patient arriving right now.
    Returns predicted minutes + confidence range + load label.
    """
    try:
        X = build_features(req)
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))

    log_pred = float(MODEL.predict(X)[0])
    minutes  = float(np.expm1(log_pred))
    minutes  = max(0.0, round(minutes, 1))

    # Confidence interval: ±1 MAE, scaled by load
    margin = METRICS["mae"] * req.hourly_load_factor
    low    = max(0.0, round(minutes - margin, 1))
    high   = round(minutes + margin, 1)

    return PredictResponse(
        predicted_wait_min   = minutes,
        confidence_range_low = low,
        confidence_range_high= high,
        load_level           = load_label(minutes),
        recommendation       = recommendation(minutes, req.urgency),
        timestamp            = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


@app.post("/predict/bulk", tags=["Prediction"])
def predict_bulk(body: BulkRequest):
    """
    Predict wait times for up to 50 patients in one call.
    Useful for queue management dashboards.
    """
    results = []
    for req in body.requests:
        try:
            X        = build_features(req)
            log_pred = float(MODEL.predict(X)[0])
            minutes  = max(0.0, round(float(np.expm1(log_pred)), 1))
            margin   = METRICS["mae"] * req.hourly_load_factor
            results.append({
                "predicted_wait_min":   minutes,
                "confidence_range_low": max(0.0, round(minutes - margin, 1)),
                "confidence_range_high":round(minutes + margin, 1),
                "load_level":           load_label(minutes),
                "recommendation":       recommendation(minutes, req.urgency),
            })
        except Exception as e:
            results.append({"error": str(e)})
    return {"count": len(results), "predictions": results}


@app.get("/forecast", tags=["Forecast"])
def forecast(
    day_of_week: int = 0,
    month: int       = 6,
    doctors: int     = 5,
    is_holiday: bool = False,
):
    """
    Forecast avg predicted wait for every hour of a given day.
    Used by the staff dashboard chart.
    """
    if not (0 <= day_of_week <= 6):
        raise HTTPException(400, "day_of_week must be 0-6")

    is_weekend   = day_of_week >= 5
    # Hourly load factor table (matches dataset generation)
    load_map = {
        7:0.4, 8:0.8, 9:1.2, 10:1.5, 11:1.6, 12:1.4,
        13:1.3, 14:1.5, 15:1.6, 16:1.7, 17:1.8, 18:1.9,
        19:1.7, 20:1.4, 21:0.9
    }
    month_season = {
        1:1.4, 2:1.3, 3:1.1, 4:0.95, 5:0.9, 6:0.85,
        7:0.85, 8:0.9, 9:1.0, 10:1.1, 11:1.2, 12:1.3
    }[month]

    hourly = []
    for hour in range(7, 22):
        hl  = load_map.get(hour, 1.0)
        # Estimate queue depth from load factor (heuristic for forecast)
        est_queue = int(round(hl * (3 if is_weekend else 2) * (1.5 if is_holiday else 1)))
        req = PredictRequest(
            queue_depth        = est_queue,
            doctors_available  = doctors,
            hour_of_day        = hour,
            day_of_week        = day_of_week,
            month              = month,
            is_weekend         = is_weekend,
            is_holiday         = is_holiday,
            is_booked          = False,
            urgency            = "low",
            hourly_load_factor = hl,
            month_season_factor= month_season,
        )
        X        = build_features(req)
        log_pred = float(MODEL.predict(X)[0])
        minutes  = max(0.0, round(float(np.expm1(log_pred)), 1))
        hourly.append({
            "hour":              hour,
            "predicted_wait_min":minutes,
            "load_level":        load_label(minutes),
            "est_queue":         est_queue,
        })

    best_hour  = min(hourly, key=lambda x: x["predicted_wait_min"])
    worst_hour = max(hourly, key=lambda x: x["predicted_wait_min"])

    return {
        "day_of_week":  day_of_week,
        "month":        month,
        "doctors":      doctors,
        "is_holiday":   is_holiday,
        "best_time":    f"{best_hour['hour']}:00 ({best_hour['predicted_wait_min']} min)",
        "worst_time":   f"{worst_hour['hour']}:00 ({worst_hour['predicted_wait_min']} min)",
        "hourly_forecast": hourly,
    }


@app.get("/model/info", tags=["Info"])
def model_info():
    """Return model performance metrics and feature list."""
    return {
        "metrics":  METRICS,
        "features": FEATURES,
        "model":    "XGBoost Regressor",
        "target":   "log(1 + wait_time_min) → converted back to minutes",
        "train_period": "Jan 2024 – Oct 2024",
        "test_period":  "Nov 2024 – Dec 2024",
    }
