"""
AI Road Safety Agent & Spatial Road Intelligence Engine.
Uses BallTree (Haversine) over all 110,585 London STATS19 collisions to inspect
any clicked road/junction, diagnose historical accident causes, generate
tailored safety precautions, and answer interactive driver questions using
real data + live XGBoost/TreeSHAP counterfactuals.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:3b")

LONDON_BOROUGHS: dict[str, str] = {
    "E09000001": "City of London",
    "E09000002": "Barking & Dagenham",
    "E09000003": "Barnet",
    "E09000004": "Bexley",
    "E09000005": "Brent",
    "E09000006": "Bromley",
    "E09000007": "Camden",
    "E09000008": "Croydon",
    "E09000009": "Ealing",
    "E09000010": "Enfield",
    "E09000011": "Greenwich",
    "E09000012": "Hackney",
    "E09000013": "Hammersmith & Fulham",
    "E09000014": "Haringey",
    "E09000015": "Harrow",
    "E09000016": "Havering",
    "E09000017": "Hillingdon",
    "E09000018": "Hounslow",
    "E09000019": "Islington",
    "E09000020": "Kensington & Chelsea",
    "E09000021": "Kingston upon Thames",
    "E09000022": "Lambeth",
    "E09000023": "Lewisham",
    "E09000024": "Merton",
    "E09000025": "Newham",
    "E09000026": "Redbridge",
    "E09000027": "Richmond upon Thames",
    "E09000028": "Southwark",
    "E09000029": "Sutton",
    "E09000030": "Tower Hamlets",
    "E09000031": "Waltham Forest",
    "E09000032": "Wandsworth",
    "E09000033": "Westminster",
}

ROAD_CLASS_PREFIX = {1: "M", 2: "A(M)", 3: "A", 4: "B", 5: "C", 6: "Local"}
EARTH_RADIUS_M = 6371000.0


class RoadSpatialIndex:
    """Fast in-memory Haversine BallTree over London STATS19 collisions."""

    def __init__(self, csv_path: str):
        cols = [
            "latitude",
            "longitude",
            "local_authority_ons_district",
            "first_road_class",
            "first_road_number",
            "road_type_label",
            "speed_limit",
            "light_label",
            "weather_label",
            "surface_label",
            "hour",
            "is_weekend",
            "is_rush_hour",
            "has_motorcycle",
            "has_bicycle",
            "has_car",
            "has_heavy_vehicle",
            "is_severe",
            "year",
        ]
        df = pd.read_csv(csv_path, usecols=cols)
        df = df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
        self.df = df
        coords_rad = np.radians(df[["latitude", "longitude"]].values)
        self.tree = BallTree(coords_rad, metric="haversine")

    def query_radius(self, lat: float, lon: float, radius_m: float = 250.0) -> tuple[pd.DataFrame, float]:
        """Query collisions within radius_m; auto-expand up to 800m if sparse."""
        pt = np.radians([[lat, lon]])
        for r in (radius_m, 450.0, 800.0):
            if r < radius_m:
                continue
            idx = self.tree.query_radius(pt, r=r / EARTH_RADIUS_M)[0]
            if len(idx) >= 8 or r == 800.0:
                return self.df.iloc[idx], r
        return self.df.iloc[[]], radius_m


def _infer_road_label(sub: pd.DataFrame) -> tuple[str, str]:
    if sub.empty:
        return "Unclassified Road", "Greater London"

    b_code = str(sub["local_authority_ons_district"].mode().iloc[0]) if not sub["local_authority_ons_district"].dropna().empty else ""
    borough = LONDON_BOROUGHS.get(b_code, "Greater London")

    numbered = sub[sub["first_road_number"].fillna(0) > 0]
    if not numbered.empty:
        top_num = int(numbered["first_road_number"].mode().iloc[0])
        cls_series = numbered.loc[numbered["first_road_number"] == top_num, "first_road_class"].dropna()
        cls_code = int(cls_series.mode().iloc[0]) if not cls_series.empty else 3
        prefix = ROAD_CLASS_PREFIX.get(cls_code, "A")
        if prefix == "Local":
            road_name = f"Road {top_num}"
        else:
            road_name = f"{prefix}{top_num}"
    else:
        rt = str(sub["road_type_label"].mode().iloc[0]) if not sub["road_type_label"].dropna().empty else "Urban Road"
        road_name = f"{rt} Sector"

    return f"{road_name} · {borough}", borough


def analyze_road_location(
    spatial_index: RoadSpatialIndex,
    lat: float,
    lon: float,
    radius_m: float,
    predict_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Full diagnostic report for any clicked road on the London map."""
    sub, used_radius = spatial_index.query_radius(lat, lon, radius_m)
    road_label, borough = _infer_road_label(sub)
    total = int(len(sub))

    if total == 0:
        return {
            "road_label": "Low-Incident Sector · Greater London",
            "borough": "Greater London",
            "latitude": round(lat, 5),
            "longitude": round(lon, 5),
            "search_radius_m": int(used_radius),
            "collisions": 0,
            "severe": 0,
            "severe_rate": 0.0,
            "dominant_speed_limit": 30,
            "dominant_road_type": "Single carriageway",
            "peak_hours": [],
            "causes": [
                {
                    "title": "No historical STATS19 collisions within 800m",
                    "share_pct": 0.0,
                    "detail": "This coordinate lies outside recorded personal-injury collision zones.",
                    "severity": "low",
                }
            ],
            "precautions": [
                "Maintain standard urban speed limits and watch for pedestrians at junctions.",
                "Click closer to a glowing hotspot or main London corridor for dense historical telemetry.",
            ],
            "xgb_prediction": None,
            "agent_briefing": (
                f"No recorded STATS19 collisions were found within {int(used_radius)}m of "
                f"({lat:.4f}, {lon:.4f}). Try clicking along a main London road or glowing DBSCAN hotspot."
            ),
        }

    severe = int(sub["is_severe"].sum())
    severe_rate = round(severe / total * 100, 1)

    speed_limit = int(sub["speed_limit"].dropna().mode().iloc[0]) if not sub["speed_limit"].dropna().empty else 30
    if speed_limit not in (20, 30, 40, 50, 60, 70):
        speed_limit = 30
    road_type = str(sub["road_type_label"].dropna().mode().iloc[0]) if not sub["road_type_label"].dropna().empty else "Single carriageway"
    top_light = str(sub["light_label"].dropna().mode().iloc[0]) if not sub["light_label"].dropna().empty else "Daylight"
    top_weather = str(sub["weather_label"].dropna().mode().iloc[0]) if not sub["weather_label"].dropna().empty else "Fine (no high winds)"
    top_surface = str(sub["surface_label"].dropna().mode().iloc[0]) if not sub["surface_label"].dropna().empty else "Dry"

    # Key cause metrics
    dark_mask = sub["light_label"] != "Daylight"
    dark_pct = round(float(dark_mask.mean() * 100), 1)
    dark_sev = round(float(sub.loc[dark_mask, "is_severe"].mean() * 100), 1) if dark_mask.any() else 0.0

    wet_mask = sub["surface_label"].isin(["Wet or damp", "Frost or ice", "Snow", "Flood over 3cm"])
    wet_pct = round(float(wet_mask.mean() * 100), 1)

    moto_pct = round(float((sub["has_motorcycle"] == 1).mean() * 100), 1)
    bike_pct = round(float((sub["has_bicycle"] == 1).mean() * 100), 1)
    vru_mask = (sub["has_motorcycle"] == 1) | (sub["has_bicycle"] == 1)
    vru_pct = round(float(vru_mask.mean() * 100), 1)
    vru_sev = round(float(sub.loc[vru_mask, "is_severe"].mean() * 100), 1) if vru_mask.any() else 0.0

    heavy_pct = round(float((sub["has_heavy_vehicle"] == 1).mean() * 100), 1)
    rush_pct = round(float((sub["is_rush_hour"] == 1).mean() * 100), 1)
    high_spd_pct = round(float((sub["speed_limit"] >= 40).mean() * 100), 1)

    # Peak hours
    hour_counts = sub["hour"].value_counts().head(3)
    peak_hours = [f"{int(h):02d}:00–{(int(h)+1)%24:02d}:00" for h in hour_counts.index]
    peak_hour_int = int(hour_counts.index[0]) if len(hour_counts) else 17

    # Run live XGBoost + TreeSHAP for this road's typical risk profile
    xgb_pred = predict_fn(
        latitude=lat,
        longitude=lon,
        speed_limit=speed_limit,
        hour_of_day=peak_hour_int,
        road_type=road_type,
        light_condition="Darkness - lights lit" if dark_pct >= 35 else top_light,
        weather=top_weather,
        road_surface="Wet or damp" if wet_pct >= 25 else top_surface,
        has_motorcycle=moto_pct >= 22,
        has_bicycle=bike_pct >= 22,
        has_heavy_vehicle=heavy_pct >= 15,
    )

    # Build ranked "What Caused Accidents Here" list
    causes: list[dict[str, Any]] = []
    if vru_pct >= 20:
        causes.append({
            "title": "Vulnerable Road User (VRU) Exposure",
            "share_pct": vru_pct,
            "detail": f"Motorcycles ({moto_pct}%) & bicycles ({bike_pct}%) appear in {vru_pct}% of collisions ({vru_sev}% KSI).",
            "severity": "critical" if vru_pct >= 40 or vru_sev >= 22 else "high",
        })
    if dark_pct >= 22:
        causes.append({
            "title": "Reduced Visibility & Night Driving",
            "share_pct": dark_pct,
            "detail": f"{dark_pct}% of crashes occurred in darkness, with a {dark_sev}% severe injury rate.",
            "severity": "critical" if dark_sev >= 22 else "high",
        })
    if rush_pct >= 28:
        causes.append({
            "title": "Peak Rush-Hour Congestion Conflicts",
            "share_pct": rush_pct,
            "detail": f"{rush_pct}% clustered during commuter peaks (heaviest around {', '.join(peak_hours[:2])}).",
            "severity": "high" if rush_pct >= 38 else "moderate",
        })
    if wet_pct >= 15:
        causes.append({
            "title": "Wet / Slippery Surface Traction Loss",
            "share_pct": wet_pct,
            "detail": f"{wet_pct}% occurred on wet, damp, or icy pavement.",
            "severity": "high" if wet_pct >= 25 else "moderate",
        })
    if high_spd_pct >= 15 or speed_limit >= 40:
        causes.append({
            "title": f"Elevated Speed Corridor ({speed_limit} mph)",
            "share_pct": max(high_spd_pct, 25.0),
            "detail": f"Higher kinetic energy zone ({high_spd_pct}% of crashes on ≥40 mph segments).",
            "severity": "critical" if speed_limit >= 50 else "high",
        })
    if heavy_pct >= 10:
        causes.append({
            "title": "Heavy Vehicle / Bus Blind-Spot Conflicts",
            "share_pct": heavy_pct,
            "detail": f"HGVs or buses involved in {heavy_pct}% of incidents along this stretch.",
            "severity": "moderate",
        })
    if not causes:
        causes.append({
            "title": f"Urban {road_type} Junction Conflicts",
            "share_pct": 100.0,
            "detail": f"Most incidents occurred on {road_type.lower()} segments during {top_light.lower()}.",
            "severity": "moderate",
        })

    causes.sort(key=lambda c: c["share_pct"], reverse=True)

    # Build actionable "What to Be Careful About" precautions
    precautions: list[str] = []
    if vru_pct >= 25:
        precautions.append(
            f"Double-check mirrors & left/right blind spots before turning or lane-changing — {vru_pct}% of crashes here involve cyclists or motorcyclists."
        )
    if dark_pct >= 25:
        precautions.append(
            f"Exercise extra caution after dusk ({dark_pct}% night share; {dark_sev}% KSI) — reduce approach speed at junctions and watch for unlit crossings."
        )
    if rush_pct >= 30 and peak_hours:
        precautions.append(
            f"Avoid abrupt lane merges during peak windows ({', '.join(peak_hours[:2])}) when stop-start traffic drives rear-end and side-swipe collisions."
        )
    if wet_pct >= 16:
        precautions.append(
            f"Increase following distance by 2× in rain — {wet_pct}% of collisions here happened on wet/damp road surfaces."
        )
    if speed_limit >= 40 or high_spd_pct >= 15:
        precautions.append(
            f"Strictly observe the {speed_limit} mph limit and anticipate braking zones early; severity rises sharply on faster corridors."
        )
    if heavy_pct >= 12:
        precautions.append(
            f"Stay out of bus and HGV blind zones when passing or queuing ({heavy_pct}% heavy-vehicle involvement)."
        )
    if road_type == "Roundabout":
        precautions.append("Yield cleanly on roundabout entry and watch for two-wheelers filtering on the inside lane.")
    elif road_type == "Dual carriageway":
        precautions.append("Watch for fast-merging slip-road traffic and sudden queue build-ups on dual carriageway sections.")
    if len(precautions) < 3:
        precautions.append(
            f"Stay alert approaching pedestrian crossings and junctions along {road_label}, especially around {peak_hours[0] if peak_hours else '17:00–18:00'}."
        )

    risk_pct = round(xgb_pred["risk_score"] * 100, 1)
    top_cause_txt = causes[0]["title"].lower()
    briefing = (
        f"Sector {road_label} ({int(used_radius)}m radius): {total:,} historical collisions "
        f"({severe_rate}% severe KSI, vs 16.4% London avg). "
        f"Primary driver is {top_cause_txt}. "
        f"XGBoost rates typical peak-condition severity risk at {risk_pct}% ({xgb_pred['risk_level']}). "
        f"Key watch-out: {precautions[0]}"
    )

    # Build compact visual hazard badges for scannable HUD chips
    hazard_badges: list[dict[str, str]] = []
    if vru_pct >= 25:
        hazard_badges.append({
            "icon": "⚠",
            "label": f"VRU Blind Spots ({vru_pct:.0f}%)",
            "tier": "critical" if vru_pct >= 40 else "high",
            "tip": f"Check mirrors & blind spots — {vru_pct}% of collisions involve cyclists ({bike_pct}%) or motorcycles ({moto_pct}%).",
        })
    if dark_pct >= 25:
        hazard_badges.append({
            "icon": "☾",
            "label": f"Night Risk ({dark_pct:.0f}%)",
            "tier": "critical" if dark_sev >= 20 else "high",
            "tip": f"{dark_pct}% of collisions happen after dark with a {dark_sev}% severe injury rate.",
        })
    if wet_pct >= 15:
        hazard_badges.append({
            "icon": "☔",
            "label": f"Wet Braking ({wet_pct:.0f}%)",
            "tier": "moderate",
            "tip": f"Double following distance in rain — {wet_pct}% occurred on wet or slippery pavement.",
        })
    if rush_pct >= 28 and peak_hours:
        hazard_badges.append({
            "icon": "⏱",
            "label": f"Peak {peak_hours[0].split('–')[0]}",
            "tier": "high" if rush_pct >= 38 else "moderate",
            "tip": f"{rush_pct}% clustered in commuter peaks ({', '.join(peak_hours[:2])}).",
        })
    if heavy_pct >= 12:
        hazard_badges.append({
            "icon": "⛟",
            "label": f"HGV/Bus Zones ({heavy_pct:.0f}%)",
            "tier": "moderate",
            "tip": f"Avoid bus/HGV blind zones — involved in {heavy_pct}% of incidents here.",
        })
    if speed_limit >= 40:
        hazard_badges.append({
            "icon": "⚡",
            "label": f"{speed_limit} mph Corridor",
            "tier": "critical" if speed_limit >= 50 else "high",
            "tip": f"Higher-speed corridor ({speed_limit} mph) — anticipate braking zones early.",
        })
    if not hazard_badges:
        hazard_badges.append({
            "icon": "◈",
            "label": f"{road_type}",
            "tier": "low",
            "tip": f"Standard urban caution on {road_type.lower()} segments.",
        })

    return {
        "road_label": road_label,
        "borough": borough,
        "latitude": round(lat, 5),
        "longitude": round(lon, 5),
        "search_radius_m": int(used_radius),
        "collisions": total,
        "severe": severe,
        "severe_rate": severe_rate,
        "dominant_speed_limit": speed_limit,
        "dominant_road_type": road_type,
        "peak_hours": peak_hours,
        "metrics": {
            "dark_pct": dark_pct,
            "wet_pct": wet_pct,
            "vru_pct": vru_pct,
            "moto_pct": moto_pct,
            "bike_pct": bike_pct,
            "rush_pct": rush_pct,
            "heavy_pct": heavy_pct,
        },
        "causes": causes[:5],
        "precautions": precautions[:4],
        "hazard_badges": hazard_badges[:4],
        "xgb_prediction": xgb_pred,
        "agent_briefing": briefing,
    }


def list_ollama_models() -> dict[str, Any]:
    """Query local Ollama server for installed models (zero API keys required)."""
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m["name"] for m in data.get("models", []) if "name" in m]
        default = DEFAULT_OLLAMA_MODEL if DEFAULT_OLLAMA_MODEL in models else (models[0] if models else None)
        return {"available": len(models) > 0, "default_model": default, "models": models}
    except Exception:
        return {"available": False, "default_model": None, "models": []}


def _call_ollama_chat(model: str, system_prompt: str, user_prompt: str, timeout: float = 35.0) -> str | None:
    """Call local Ollama /api/chat endpoint with strict data grounding."""
    body = json.dumps({
        "model": model,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 360},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }).encode("utf-8")

    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        content = payload.get("message", {}).get("content", "").strip()
        return content or None
    except (urllib.error.URLError, TimeoutError, Exception):
        return None


ROAD_DOMAIN_KEYWORDS = {
    "road", "street", "lane", "junction", "roundabout", "highway", "corridor", "borough", "london",
    "accident", "accidents", "crash", "crashes", "collision", "collisions", "incident", "incidents",
    "risk", "risky", "safe", "safety", "danger", "dangerous", "hazard", "severe", "severity", "ksi", "fatal",
    "cause", "causes", "caused", "why", "reason", "factor", "factors", "driver", "drivers", "driving", "drive",
    "careful", "watch", "precaution", "precautions", "tip", "tips", "advice", "avoid",
    "speed", "mph", "limit", "fast", "slow", "brake", "braking", "blind", "mirror",
    "night", "dark", "darkness", "day", "daylight", "dusk", "dawn", "light", "lighting", "unlit", "visibility",
    "rain", "raining", "wet", "snow", "fog", "ice", "weather", "surface", "slippery", "dry", "storm",
    "rush", "peak", "hour", "hours", "time", "morning", "evening", "weekend", "weekday", "traffic", "busy",
    "car", "cars", "moto", "motorcycle", "motorbike", "scooter", "bike", "bicycle", "cyclist", "pedestrian",
    "vru", "bus", "truck", "lorry", "hgv", "heavy", "vehicle", "vehicles", "rider", "ride", "walk", "walking",
    "hotspot", "hotspots", "cluster", "dbscan", "xgb", "xgboost", "shap", "model", "predict", "prediction",
    "here", "this", "area", "sector", "route", "commute", "crossing", "turn", "turning", "merge",
}

GREETING_WORDS = {"hi", "hello", "hey", "yo", "help", "start", "menu", "what can you do"}


def _check_relevance(message: str) -> str:
    """Return 'greeting', 'relevant', or 'off_topic'."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", message.lower()).strip()
    if not cleaned:
        return "off_topic"
    if cleaned in GREETING_WORDS:
        return "greeting"
    tokens = set(cleaned.split())
    if tokens & ROAD_DOMAIN_KEYWORDS:
        return "relevant"
    # Check for UK road names like A40, M25, B100
    if re.search(r"\b[abm]\d{1,4}\b", cleaned):
        return "relevant"
    return "off_topic"


def answer_agent_question(
    message: str,
    road_intel: dict[str, Any] | None,
    predict_fn: Callable[..., dict[str, Any]],
    ollama_model: str | None = None,
) -> dict[str, Any]:
    """
    Conversational AI Road Safety Agent powered by local Ollama (no API keys),
    strictly grounded in real STATS19 history + live XGBoost/TreeSHAP simulations,
    with domain relevance guardrails so off-topic prompts are cleanly declined.
    """
    q = message.strip().lower()
    intent = _check_relevance(message)

    if intent == "off_topic":
        road_hint = f" about **{road_intel['road_label']}**" if road_intel and road_intel.get("collisions", 0) > 0 else ""
        return {
            "reply": (
                f"I'm the **Road Risk Intelligence Co-Pilot** — I can only answer questions about London road safety, "
                f"accident causes, risk conditions, and driving precautions{road_hint}.\n"
                f"Try asking: *\"What caused accidents here?\"* or *\"Is this road safe in the rain at night?\"*"
            ),
            "engine": "guardrail",
            "suggested_questions": [
                "What caused most accidents here?",
                "What should I be careful about?",
                "What if it's raining at night?",
            ],
        }

    if intent == "greeting":
        road_hint = f" I'm currently locked onto **{road_intel['road_label']}**." if road_intel and road_intel.get("collisions", 0) > 0 else " Click any London road on the map to get started."
        return {
            "reply": (
                f"Hello! I'm your **Road Risk Intelligence Co-Pilot** (powered by local Ollama + XGBoost).{road_hint}\n"
                f"Ask me what caused accidents on a road, what to be careful about, or test scenarios like night/rain/motorcycle risk."
            ),
            "engine": "guardrail",
        }
    if not road_intel or road_intel.get("collisions", 0) == 0:
        return {
            "reply": (
                "Click any road or glowing DBSCAN hotspot on the London map first so I can lock onto "
                "its STATS19 collision history, diagnose what caused accidents there, and run live XGBoost risk checks for you."
            ),
            "engine": "local-telemetry",
            "suggested_questions": [
                "What caused most accidents here?",
                "Is it safe to ride a motorcycle at night?",
                "What if it's raining during rush hour?",
            ],
        }

    road = road_intel["road_label"]
    lat = road_intel["latitude"]
    lon = road_intel["longitude"]
    speed = road_intel["dominant_speed_limit"]
    road_type = road_intel["dominant_road_type"]
    m = road_intel["metrics"]

    # Detect what-if scenario modifiers in user's question
    is_night = any(w in q for w in ["night", "dark", "evening", "midnight", "late", "unlit"])
    is_rain = any(w in q for w in ["rain", "wet", "storm", "slippery", "fog", "snow", "ice"])
    is_moto = any(w in q for w in ["moto", "motorbike", "scooter", "motorcycle"])
    is_cycle = any(w in q for w in ["cycl", "bicycle", "bike"]) and not is_moto
    is_heavy = any(w in q for w in ["truck", "lorry", "bus", "hgv", "heavy"])
    is_rush = any(w in q for w in ["rush", "commute", "peak", "morning", "traffic"])
    speed_match = re.search(r"\b(20|30|40|50|60|70)\s*mph\b", q)
    sim_speed = int(speed_match.group(1)) if speed_match else speed

    # Run live XGBoost + TreeSHAP counterfactual if scenario modifiers are mentioned
    simulation = None
    if is_night or is_rain or is_moto or is_cycle or is_heavy or speed_match or is_rush:
        sim_hour = 22 if is_night else (18 if is_rush else 14)
        sim_light = "Darkness - lights unlit" if "unlit" in q else ("Darkness - lights lit" if is_night else "Daylight")
        sim_weather = "Raining (no high winds)" if is_rain else "Fine (no high winds)"
        sim_surface = "Wet or damp" if is_rain else "Dry"

        simulation = predict_fn(
            latitude=lat,
            longitude=lon,
            speed_limit=sim_speed,
            hour_of_day=sim_hour,
            road_type=road_type,
            light_condition=sim_light,
            weather=sim_weather,
            road_surface=sim_surface,
            has_motorcycle=is_moto,
            has_bicycle=is_cycle,
            has_heavy_vehicle=is_heavy,
        )

    # Attempt local Ollama LLM generation grounded strictly in real road + XGBoost context
    ollama_info = list_ollama_models()
    chosen_model = ollama_model or ollama_info.get("default_model")
    if ollama_info["available"] and chosen_model:
        causes_txt = "; ".join(f"{c['title']} ({c['share_pct']}%: {c['detail']})" for c in road_intel["causes"][:4])
        precautions_txt = "; ".join(road_intel["precautions"][:4])
        xgb_base = road_intel.get("xgb_prediction") or {}
        sim_block = ""
        if simulation:
            top_shap = ", ".join(
                f"{s['feature']} ({'+' if s['impact'] >= 0 else ''}{s['impact']:.2f})"
                for s in simulation["shap_contributions"][:4]
            )
            sim_block = (
                f"\nLive XGBoost What-If Simulation for user's scenario: "
                f"{simulation['risk_score']*100:.1f}% KSI probability ({simulation['risk_level']} Risk, "
                f"{simulation['relative_risk']}x London baseline). Top TreeSHAP drivers: {top_shap}."
            )

        system_prompt = (
            "You are the Road Risk Intelligence AI Co-Pilot for Metropolitan London. "
            "If the user's question is NOT about road safety, driving, collisions, weather/lighting, traffic, or this London road, "
            "politely refuse in 1 sentence and state you only answer London road safety questions. "
            "Otherwise, be ultra-concise: reply in at most 3 punchy bullet points (under 60 words total) "
            "using ONLY the real STATS19 and XGBoost/TreeSHAP telemetry provided."
        )
        user_prompt = (
            f"ROAD TELEMETRY:\n"
            f"- Road: {road} (within {road_intel['search_radius_m']}m)\n"
            f"- Historical Collisions: {road_intel['collisions']} | Severe KSI: {road_intel['severe_rate']}% (London avg 16.4%)\n"
            f"- Speed Limit: {speed} mph | Road Type: {road_type} | Peak Hours: {', '.join(road_intel['peak_hours'])}\n"
            f"- Metrics: Darkness {m['dark_pct']}%, Wet Surface {m['wet_pct']}%, VRU {m['vru_pct']}% (Moto {m['moto_pct']}%, Bike {m['bike_pct']}%), Rush Hour {m['rush_pct']}%, Heavy Vehicle {m['heavy_pct']}%\n"
            f"- Baseline XGBoost Risk: {round(xgb_base.get('risk_score', 0)*100, 1)}% ({xgb_base.get('risk_level', 'N/A')})\n"
            f"- Historical Causes: {causes_txt}\n"
            f"- Safety Precautions: {precautions_txt}{sim_block}\n\n"
            f"USER QUESTION: {message}"
        )

        llm_reply = _call_ollama_chat(chosen_model, system_prompt, user_prompt)
        if llm_reply:
            return {
                "reply": llm_reply,
                "engine": f"ollama:{chosen_model}",
                "simulation": simulation,
                "suggested_questions": [
                    "What caused most accidents on this road?",
                    "What if it's raining at night on a motorcycle?",
                    "What are the safest hours to drive here?",
                ],
            }

    # Fallback deterministic response if Ollama is unavailable
    if simulation:
        pct = round(simulation["risk_score"] * 100, 1)
        top_drivers = ", ".join(
            f"{s['feature']} ({'+' if s['impact'] >= 0 else ''}{s['impact']:.2f})"
            for s in simulation["shap_contributions"][:3]
        )
        reply = (
            f"Live XGBoost simulation for **{road}**: **{pct}% KSI probability ({simulation['risk_level']} Risk, "
            f"{simulation['relative_risk']}× London baseline)**.\n"
            f"• Top TreeSHAP drivers: {top_drivers}.\n"
            f"• Key precaution: {road_intel['precautions'][0]}"
        )
        return {"reply": reply, "engine": "local-telemetry", "simulation": simulation}

    if any(w in q for w in ["cause", "why", "happen", "reason", "driver", "factor"]):
        bullet_causes = "\n".join(
            f"• {c['title']} ({c['share_pct']}%): {c['detail']}" for c in road_intel["causes"][:3]
        )
        return {
            "reply": f"Across **{road_intel['collisions']:,} collisions** near **{road}** ({road_intel['severe_rate']}% KSI):\n{bullet_causes}",
            "engine": "local-telemetry",
        }

    if any(w in q for w in ["careful", "watch", "tip", "safe", "avoid", "precaution", "advice"]):
        bullets = "\n".join(f"• {p}" for p in road_intel["precautions"])
        return {
            "reply": f"Key safety precautions for **{road}** ({speed} mph, {road_type}):\n{bullets}",
            "engine": "local-telemetry",
        }

    return {"reply": road_intel["agent_briefing"], "engine": "local-telemetry"}
