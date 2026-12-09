"""
Road Risk Intelligence — Production FastAPI Backend
Serves pre-aggregated STATS19 London analytics, spatial hotspots, real XGBoost
inference with TreeSHAP explanations, and the cyber-tactical HUD frontend.
"""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.ai_agent import (
    RoadSpatialIndex,
    analyze_road_location,
    answer_agent_question,
    list_ollama_models,
)
from backend.route_engine import compute_safe_routes, geocode_london
from backend.schemas import (
    AccidentRiskInput,
    AgentChatRequest,
    HealthResponse,
    NearestHotspot,
    RiskPredictionOutput,
    SafeRouteRequest,
    ShapContribution,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"
CACHE_DIR = ARTIFACTS_DIR / "web_cache"
FRONTEND_DIR = ROOT / "frontend"

# STATS19 numeric mappings matching raw.csv encoding
ROAD_TYPE_CODE = {
    "Roundabout": 1,
    "One way street": 2,
    "Dual carriageway": 3,
    "Single carriageway": 6,
    "Slip road": 7,
    "Unknown": 9,
}
LIGHT_CODE = {
    "Daylight": 1,
    "Darkness - lights lit": 4,
    "Darkness - lights unlit": 5,
    "Darkness - no lighting": 6,
    "Darkness - lighting unknown": 7,
}
WEATHER_CODE = {
    "Fine (no high winds)": 1,
    "Raining (no high winds)": 2,
    "Snowing (no high winds)": 3,
    "Fine + high winds": 4,
    "Raining + high winds": 5,
    "Snowing + high winds": 6,
    "Fog or mist": 7,
    "Unknown": 9,
}
SURFACE_CODE = {
    "Dry": 1,
    "Wet or damp": 2,
    "Snow": 3,
    "Frost or ice": 4,
    "Flood over 3cm": 5,
    "Unknown": 9,
}

app = FastAPI(
    title="Road Risk Intelligence Platform",
    description="Geospatial analytics, hotspot intelligence, and XGBoost collision severity risk API.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StateStore:
    preprocessor: Any = None
    model: Any = None
    calibrator: Any = None
    feature_names: list[str] = []
    num_cols: list[str] = []
    cat_cols: list[str] = []
    medians: dict[str, float] = {}
    summary: dict[str, Any] = {}
    london_map: dict[str, Any] = {}
    hotspots: list[dict[str, Any]] = []
    hotspots_by_year: dict[str, list[dict[str, Any]]] = {}
    model_intel: dict[str, Any] = {}
    spatial_index: Optional[RoadSpatialIndex] = None


store = StateStore()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_resources() -> None:
    if store.model is not None:
        return
    with open(ARTIFACTS_DIR / "preprocessor.pkl", "rb") as f:
        store.preprocessor = pickle.load(f)
    with open(ARTIFACTS_DIR / "model.pkl", "rb") as f:
        store.model = pickle.load(f)
    cal_path = ARTIFACTS_DIR / "calibrator.pkl"
    if cal_path.exists():
        with open(cal_path, "rb") as f:
            store.calibrator = pickle.load(f)

    store.num_cols = list(store.preprocessor.transformers_[0][2])
    store.cat_cols = list(store.preprocessor.transformers_[1][2])
    store.feature_names = list(store.preprocessor.get_feature_names_out())

    store.medians = json.loads((CACHE_DIR / "feature_medians.json").read_text(encoding="utf-8"))
    store.summary = json.loads((CACHE_DIR / "summary.json").read_text(encoding="utf-8"))
    store.london_map = json.loads((CACHE_DIR / "london_map.json").read_text(encoding="utf-8"))
    store.hotspots = json.loads((CACHE_DIR / "hotspots.json").read_text(encoding="utf-8"))
    by_yr_path = CACHE_DIR / "hotspots_by_year.json"
    store.hotspots_by_year = (
        json.loads(by_yr_path.read_text(encoding="utf-8"))
        if by_yr_path.exists()
        else {"ALL": store.hotspots}
    )
    store.model_intel = json.loads((CACHE_DIR / "model_intel.json").read_text(encoding="utf-8"))
    compact_points = CACHE_DIR / "road_points.csv.gz"
    points_src = compact_points if compact_points.exists() else (ARTIFACTS_DIR / "raw.csv")
    store.spatial_index = RoadSpatialIndex(str(points_src))


@app.on_event("startup")
def startup_event() -> None:
    load_resources()


def format_feature_name(raw_name: str) -> str:
    cleaned = raw_name.replace("num__", "").replace("cat__", "")
    replacements = {
        "has_motorcycle": "Motorcycle Involvement (VRU)",
        "has_bicycle": "Bicycle Involvement (VRU)",
        "has_car": "Car Involvement",
        "has_heavy_vehicle": "Heavy Vehicle (HGV/Bus)",
        "speed_limit": "Speed Limit (mph)",
        "light_conditions": "Lighting Code",
        "light_label_": "Lighting: ",
        "road_type_label_": "Road Type: ",
        "weather_label_": "Weather: ",
        "surface_label_": "Surface: ",
        "day_of_week_": "Day: ",
        "is_rush_hour": "Rush Hour Window",
        "is_weekend": "Weekend Traffic",
        "number_of_vehicles": "Vehicle Count",
        "total_vehicles": "Total Vehicles",
        "hour": "Hour of Day",
        "latitude": "Latitude Position",
        "longitude": "Longitude Position",
        "location_easting_osgr": "East-West Corridor",
        "location_northing_osgr": "North-South Corridor",
    }
    for k, v in replacements.items():
        if cleaned.startswith(k):
            return v + cleaned[len(k):].replace("_", " ")
    return cleaned.replace("_", " ").title()


@app.get("/api/v1/health", response_model=HealthResponse, tags=["System Health"])
def health_check():
    load_resources()
    return HealthResponse(
        status="online",
        service="Road Risk Intelligence Platform",
        version="2.1.0",
        model_loaded=store.model is not None,
        total_records=store.summary.get("global", {}).get("total_collisions", 0),
        test_roc_auc=float(store.model_intel.get("test_roc_auc", 0.70)),
    )


@app.get("/api/v1/dashboard/summary", tags=["Analytics"])
def get_dashboard_summary(
    borough: Optional[str] = Query(None, description="Optional ONS borough code e.g. E09000033"),
    year: Optional[int] = Query(None, description="Optional year filter (2021-2025)"),
):
    load_resources()
    if borough and borough in store.summary.get("by_borough", {}):
        block = store.summary["by_borough"][borough]
        b_meta = next((b for b in store.london_map["boroughs"] if b["code"] == borough), None)
        return {
            "scope": "borough",
            "scope_id": borough,
            "scope_name": b_meta["name"] if b_meta else borough,
            "years": store.summary["years"],
            "data": block,
        }
    if year and str(year) in store.summary.get("by_year", {}):
        return {
            "scope": "year",
            "scope_id": str(year),
            "scope_name": f"Greater London ({year})",
            "years": store.summary["years"],
            "data": store.summary["by_year"][str(year)],
        }
    return {
        "scope": "global",
        "scope_id": "ALL",
        "scope_name": "Greater London (Met Police)",
        "years": store.summary["years"],
        "data": store.summary["global"],
    }


@app.get("/api/v1/map/london", tags=["Geospatial"])
def get_london_map():
    load_resources()
    return store.london_map


@app.get("/api/v1/hotspots", tags=["Geospatial"])
def get_hotspots(
    tier: Optional[str] = Query(None, description="Filter by tier: critical, high, moderate, low"),
    year: Optional[int] = Query(None, description="Optional year filter (2021-2025)"),
    limit: int = Query(60, ge=1, le=100),
):
    load_resources()
    key = str(year) if year and str(year) in store.hotspots_by_year else "ALL"
    items = store.hotspots_by_year.get(key, store.hotspots)
    if tier:
        items = [h for h in items if h["tier"] == tier.lower()]
    return {"year": key, "count": len(items[:limit]), "hotspots": items[:limit]}


@app.get("/api/v1/model/metrics", tags=["Model Intel"])
def get_model_metrics():
    load_resources()
    return store.model_intel


@app.post("/api/v1/predict-risk", response_model=RiskPredictionOutput, tags=["Risk Prediction"])
def predict_accident_risk(payload: AccidentRiskInput):
    load_resources()
    try:
        # Build feature row aligned with preprocessor.pkl
        row: dict[str, Any] = dict(store.medians)

        is_rush = 1 if (payload.hour_of_day in [7, 8, 9, 16, 17, 18] and not payload.is_weekend) else 0

        # Approximate OSGR Easting/Northing delta from central London median
        # (51.5074, -0.1278) ~ (530000, 180400)
        approx_easting = 530000.0 + (payload.longitude - (-0.1278)) * 69200.0
        approx_northing = 180400.0 + (payload.latitude - 51.5074) * 111200.0

        row.update({
            "location_easting_osgr": approx_easting,
            "location_northing_osgr": approx_northing,
            "longitude": payload.longitude,
            "latitude": payload.latitude,
            "number_of_vehicles": payload.number_of_vehicles,
            "total_vehicles": payload.number_of_vehicles,
            "road_type": ROAD_TYPE_CODE.get(payload.road_type.value, 6),
            "speed_limit": payload.speed_limit,
            "light_conditions": LIGHT_CODE.get(payload.light_condition.value, 1),
            "weather_conditions": WEATHER_CODE.get(payload.weather.value, 1),
            "road_surface_conditions": SURFACE_CODE.get(payload.road_surface.value, 1),
            "hour": payload.hour_of_day,
            "month": payload.month,
            "is_weekend": 1 if payload.is_weekend else 0,
            "is_rush_hour": is_rush,
            "has_motorcycle": 1 if payload.has_motorcycle else 0,
            "has_bicycle": 1 if payload.has_bicycle else 0,
            "has_car": 1 if payload.has_car else 0,
            "has_heavy_vehicle": 1 if payload.has_heavy_vehicle else 0,
            "day_of_week": payload.day_of_week,
            "light_label": payload.light_condition.value,
            "surface_label": payload.road_surface.value,
            "road_type_label": payload.road_type.value,
            "weather_label": payload.weather.value,
        })

        ordered_cols = store.num_cols + store.cat_cols
        df_in = pd.DataFrame([{c: row.get(c, np.nan) for c in ordered_cols}])
        X_trans = store.preprocessor.transform(df_in)

        # Calibrated conditional probability P(KSI | collision occurred)
        raw_prob = float(store.model.predict_proba(X_trans)[0, 1])
        if store.calibrator is not None:
            prob = float(np.clip(store.calibrator.predict([raw_prob])[0], 0.005, 0.995))
        else:
            prob = raw_prob
        prob_rounded = round(prob, 4)

        baseline = 0.1637
        rel_risk = round(prob / baseline, 2)

        if prob < 0.14:
            risk_level = "Low"
        elif prob < 0.24:
            risk_level = "Moderate"
        elif prob < 0.38:
            risk_level = "High"
        else:
            risk_level = "Critical"

        # Fast exact TreeSHAP via XGBoost native pred_contribs
        X_dense = X_trans.toarray() if hasattr(X_trans, "toarray") else np.asarray(X_trans)
        dmat = xgb.DMatrix(X_dense)
        contribs = store.model.get_booster().predict(dmat, pred_contribs=True)[0][:-1]

        pairs = sorted(
            zip(store.feature_names, contribs),
            key=lambda x: abs(float(x[1])),
            reverse=True,
        )[:7]

        shap_items = [
            ShapContribution(
                feature=format_feature_name(name),
                impact=round(float(val), 4),
                direction="increases" if float(val) >= 0 else "reduces",
            )
            for name, val in pairs
        ]

        primary_factors = [
            f"{item.feature} ({'+' if item.impact >= 0 else ''}{item.impact:.2f} log-odds)"
            for item in shap_items[:4]
        ]

        # Nearest real spatial hotspot
        nearest_hs = None
        min_dist = float("inf")
        for hs in store.hotspots:
            d = haversine_km(payload.latitude, payload.longitude, hs["latitude"], hs["longitude"])
            if d < min_dist:
                min_dist = d
                nearest_hs = hs

        is_hotspot = bool(nearest_hs and min_dist <= 1.8 and nearest_hs["tier"] in ("critical", "high"))
        nearest_obj = (
            NearestHotspot(
                id=nearest_hs["id"],
                name=nearest_hs["name"],
                distance_km=round(min_dist, 2),
                tier=nearest_hs["tier"],
                collisions=nearest_hs["collisions"],
            )
            if nearest_hs
            else None
        )

        return RiskPredictionOutput(
            risk_score=prob_rounded,
            risk_level=risk_level,
            baseline_rate=baseline,
            relative_risk=rel_risk,
            primary_risk_factors=primary_factors,
            shap_contributions=shap_items,
            is_hotspot_area=is_hotspot,
            nearest_hotspot=nearest_obj,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}",
        )


def _predict_from_kwargs(**kwargs: Any) -> dict[str, Any]:
    """Internal helper to run XGBoost + TreeSHAP from road-intel or AI agent."""
    payload = AccidentRiskInput(**kwargs)
    return predict_accident_risk(payload).model_dump()


@app.get("/api/v1/road-intel", tags=["Road Intelligence"])
def get_road_intelligence(
    lat: float = Query(..., ge=49.8, le=60.9),
    lon: float = Query(..., ge=-8.6, le=1.8),
    radius_m: float = Query(250.0, ge=50.0, le=1000.0),
):
    load_resources()
    return analyze_road_location(
        store.spatial_index,
        lat=lat,
        lon=lon,
        radius_m=radius_m,
        predict_fn=_predict_from_kwargs,
    )


@app.get("/api/v1/geocode", tags=["Safe Route"])
def geocode_place(q: str = Query(..., min_length=2, max_length=120)):
    return {"query": q, "results": geocode_london(q)}


@app.post("/api/v1/safe-route", tags=["Safe Route"])
def find_safest_route(req: SafeRouteRequest):
    load_resources()
    try:
        return compute_safe_routes(
            start_lat=req.start_lat,
            start_lon=req.start_lon,
            end_lat=req.end_lat,
            end_lon=req.end_lon,
            spatial_index=store.spatial_index,
            hotspots=store.hotspots,
            predict_fn=_predict_from_kwargs,
            vehicle_mode=req.vehicle_mode.lower(),
            is_night=req.is_night,
            is_rain=req.is_rain,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Route computation failed: {str(e)}",
        )


@app.get("/api/v1/agent/models", tags=["AI Road Safety Agent"])
def get_agent_models():
    return list_ollama_models()


@app.post("/api/v1/agent/chat", tags=["AI Road Safety Agent"])
def chat_with_road_agent(req: AgentChatRequest):
    load_resources()
    road_intel = None
    if req.latitude is not None and req.longitude is not None:
        road_intel = analyze_road_location(
            store.spatial_index,
            lat=req.latitude,
            lon=req.longitude,
            radius_m=req.radius_m,
            predict_fn=_predict_from_kwargs,
        )
    return answer_agent_question(
        message=req.message,
        road_intel=road_intel,
        predict_fn=_predict_from_kwargs,
        ollama_model=req.model,
    )


# Serve static frontend files
if FRONTEND_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR)), name="assets")

    @app.get("/", include_in_schema=False)
    def serve_index():
        return FileResponse(str(FRONTEND_DIR / "index.html"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
