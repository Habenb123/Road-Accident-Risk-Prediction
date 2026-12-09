"""
Safest Route Engine (A -> B) for Road Risk Intelligence.
Fetches real alternative London road routes via free OSRM (OpenStreetMap),
scores every corridor against the 110,585 STATS19 collisions (BallTree),
DBSCAN hotspots, and live XGBoost severity model, and ranks the safest route.
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from typing import Any, Callable

import numpy as np

from backend.ai_agent import EARTH_RADIUS_M, RoadSpatialIndex

OSRM_BASE = "https://router.project-osrm.org/route/v1"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def geocode_london(query: str) -> list[dict[str, Any]]:
    """Free OpenStreetMap Nominatim search bounded to Greater London."""
    params = urllib.parse.urlencode({
        "q": f"{query}, London, UK",
        "format": "json",
        "limit": 5,
        "viewbox": "-0.52,51.70,0.34,51.28",
        "bounded": 1,
    })
    req = urllib.request.Request(
        f"{NOMINATIM_URL}?{params}",
        headers={"User-Agent": "RoadRiskIntelligence/2.0 (London STATS19 Safety App)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        return [
            {
                "name": item.get("display_name", query).split(",")[0],
                "full_name": item.get("display_name", query),
                "latitude": round(float(item["lat"]), 5),
                "longitude": round(float(item["lon"]), 5),
            }
            for item in items
        ]
    except Exception:
        return []


def _fetch_osrm_routes(coords: list[tuple[float, float]], alternatives: bool = True) -> list[dict[str, Any]]:
    """Query OSRM driving route(s) for [(lon, lat), ...]."""
    coord_str = ";".join(f"{lon:.5f},{lat:.5f}" for lon, lat in coords)
    alt_param = "3" if alternatives else "false"
    url = f"{OSRM_BASE}/driving/{coord_str}?alternatives={alt_param}&overview=full&geometries=geojson"
    req = urllib.request.Request(url, headers={"User-Agent": "RoadRiskIntelligence/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("code") == "Ok":
            return data.get("routes", [])
    except Exception:
        pass
    return []


def _sample_polyline(coords_lonlat: list[list[float]], step_m: float = 220.0) -> list[tuple[float, float]]:
    """Sample (lat, lon) points roughly every step_m meters along a route."""
    if not coords_lonlat:
        return []
    sampled = [(coords_lonlat[0][1], coords_lonlat[0][0])]
    accum = 0.0
    for i in range(1, len(coords_lonlat)):
        lon0, lat0 = coords_lonlat[i - 1]
        lon1, lat1 = coords_lonlat[i]
        d = haversine_m(lat0, lon0, lat1, lon1)
        accum += d
        if accum >= step_m:
            sampled.append((lat1, lon1))
            accum = 0.0
    last_lon, last_lat = coords_lonlat[-1]
    if sampled[-1] != (last_lat, last_lon):
        sampled.append((last_lat, last_lon))
    return sampled


def _score_single_route(
    route_obj: dict[str, Any],
    spatial_index: RoadSpatialIndex,
    hotspots: list[dict[str, Any]],
    predict_fn: Callable[..., dict[str, Any]],
    vehicle_mode: str,
    is_night: bool,
    is_rain: bool,
) -> dict[str, Any]:
    coords_lonlat = route_obj["geometry"]["coordinates"]
    distance_km = round(float(route_obj["distance"]) / 1000.0, 2)
    duration_min = round(float(route_obj["duration"]) / 60.0, 1)

    samples = _sample_polyline(coords_lonlat, step_m=220.0)
    if not samples:
        samples = [(51.5074, -0.1278)]

    # Vectorized BallTree radius query (140m corridor around route)
    pts_rad = np.radians(samples)
    radius_rad = 140.0 / EARTH_RADIUS_M
    idx_lists = spatial_index.tree.query_radius(pts_rad, r=radius_rad)

    unique_idx = set()
    segment_counts = []
    for arr in idx_lists:
        segment_counts.append(len(arr))
        unique_idx.update(arr.tolist())

    sub = spatial_index.df.iloc[list(unique_idx)] if unique_idx else spatial_index.df.iloc[[]]
    total_cols = int(len(sub))
    severe_cols = int(sub["is_severe"].sum()) if total_cols else 0
    severe_rate = round(severe_cols / max(total_cols, 1) * 100, 1) if total_cols else 0.0

    # Peak collision point along this route
    worst_pos = int(np.argmax(segment_counts)) if segment_counts else 0
    worst_lat, worst_lon = samples[worst_pos]

    # Identify DBSCAN hotspots within 260m of this route
    crossed_hotspots = []
    seen_hs = set()
    for hs in hotspots:
        if hs["id"] in seen_hs:
            continue
        # Fast bounding check before haversine
        for slat, slon in samples:
            if abs(slat - hs["latitude"]) < 0.003 and abs(slon - hs["longitude"]) < 0.0045:
                if haversine_m(slat, slon, hs["latitude"], hs["longitude"]) <= 260.0:
                    seen_hs.add(hs["id"])
                    crossed_hotspots.append({
                        "id": hs["id"],
                        "name": hs["name"],
                        "tier": hs["tier"],
                        "latitude": hs["latitude"],
                        "longitude": hs["longitude"],
                        "collisions": hs["collisions"],
                    })
                    break

    critical_hs_count = sum(1 for h in crossed_hotspots if h["tier"] in ("critical", "high"))

    # Live XGBoost severity score on the route's riskiest corridor under user conditions
    dom_speed = int(sub["speed_limit"].dropna().mode().iloc[0]) if total_cols and not sub["speed_limit"].dropna().empty else 30
    if dom_speed not in (20, 30, 40, 50, 60, 70):
        dom_speed = 30
    dom_road = str(sub["road_type_label"].dropna().mode().iloc[0]) if total_cols and not sub["road_type_label"].dropna().empty else "Single carriageway"

    xgb_res = predict_fn(
        latitude=worst_lat,
        longitude=worst_lon,
        speed_limit=dom_speed,
        hour_of_day=22 if is_night else 17,
        road_type=dom_road,
        light_condition="Darkness - lights lit" if is_night else "Daylight",
        weather="Raining (no high winds)" if is_rain else "Fine (no high winds)",
        road_surface="Wet or damp" if is_rain else "Dry",
        has_motorcycle=(vehicle_mode == "motorcycle"),
        has_bicycle=(vehicle_mode == "bicycle"),
        has_car=(vehicle_mode == "car"),
        has_heavy_vehicle=False,
    )
    xgb_prob = float(xgb_res["risk_score"])

    # Route Risk Index (0–100): density per km + severe KSI density + DBSCAN hotspots + XGBoost risk
    cols_per_km = total_cols / max(distance_km, 0.4)
    sev_per_km = severe_cols / max(distance_km, 0.4)
    risk_score = (
        min(cols_per_km / 180.0, 1.0) * 34.0
        + min(sev_per_km / 32.0, 1.0) * 26.0
        + min(critical_hs_count / 4.0, 1.0) * 20.0
        + min(xgb_prob / 0.45, 1.0) * 20.0
    )
    risk_score = round(min(99.0, max(5.0, risk_score)), 1)

    # Compact hazard chips for this route
    hazards = []
    if critical_hs_count > 0:
        hazards.append({"icon": "◉", "label": f"{critical_hs_count} High/Crit Hotspots", "tier": "critical"})
    else:
        hazards.append({"icon": "✓", "label": "Avoids Major Hotspots", "tier": "low"})

    if total_cols > 0:
        vru_pct = round(float(((sub["has_motorcycle"] == 1) | (sub["has_bicycle"] == 1)).mean() * 100), 0)
        dark_pct = round(float((sub["light_label"] != "Daylight").mean() * 100), 0)
        wet_pct = round(float(sub["surface_label"].isin(["Wet or damp", "Frost or ice", "Flood over 3cm"]).mean() * 100), 0)
        if vru_pct >= 28:
            hazards.append({"icon": "⚠", "label": f"VRU Corridor ({int(vru_pct)}%)", "tier": "high"})
        if is_night or dark_pct >= 32:
            hazards.append({"icon": "☾", "label": f"Night Exposure ({int(dark_pct)}%)", "tier": "high"})
        if is_rain or wet_pct >= 20:
            hazards.append({"icon": "☔", "label": f"Wet Braking ({int(wet_pct)}%)", "tier": "moderate"})

    # Convert [lon, lat] -> [lat, lon] for Leaflet polyline
    leaflet_coords = [[round(lat, 5), round(lon, 5)] for lon, lat in coords_lonlat]

    return {
        "distance_km": distance_km,
        "duration_min": duration_min,
        "collisions_along_route": total_cols,
        "severe_along_route": severe_cols,
        "severe_rate": severe_rate,
        "cols_per_km": round(cols_per_km, 1),
        "hotspots_crossed": crossed_hotspots,
        "xgb_ksi_prob": round(xgb_prob * 100, 1),
        "risk_score": risk_score,
        "hazards": hazards[:4],
        "coordinates": leaflet_coords,
    }


def compute_safe_routes(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    spatial_index: RoadSpatialIndex,
    hotspots: list[dict[str, Any]],
    predict_fn: Callable[..., dict[str, Any]],
    vehicle_mode: str = "car",
    is_night: bool = False,
    is_rain: bool = False,
) -> dict[str, Any]:
    """Fetch multiple London routes via OSRM and rank them from Safest to Riskiest."""
    raw_routes = _fetch_osrm_routes([(start_lon, start_lat), (end_lon, end_lat)], alternatives=True)

    # If OSRM returns < 2 routes, generate 2 subtle perpendicular detour waypoints to find safer alternatives
    if len(raw_routes) < 2:
        mid_lat = (start_lat + end_lat) / 2.0
        mid_lon = (start_lon + end_lon) / 2.0
        dlat = end_lat - start_lat
        dlon = end_lon - start_lon
        dist = math.hypot(dlat, dlon) or 0.02
        offset = min(0.018, max(0.006, dist * 0.22))
        perp_lat = -dlon / dist * offset
        perp_lon = dlat / dist * offset

        for sign in (1.0, -1.0):
            detour = _fetch_osrm_routes(
                [
                    (start_lon, start_lat),
                    (mid_lon + sign * perp_lon, mid_lat + sign * perp_lat),
                    (end_lon, end_lat),
                ],
                alternatives=False,
            )
            if detour:
                raw_routes.append(detour[0])

    if not raw_routes:
        raise ValueError("Unable to fetch road routes from OpenStreetMap OSRM right now.")

    # Deduplicate routes with virtually identical distance & duration
    deduped = []
    seen_sig = set()
    for r in raw_routes:
        sig = (round(r["distance"], -2), round(r["duration"], -1))
        if sig not in seen_sig:
            seen_sig.add(sig)
            deduped.append(r)

    scored = [
        _score_single_route(
            r, spatial_index, hotspots, predict_fn, vehicle_mode, is_night, is_rain
        )
        for r in deduped[:3]
    ]

    # Sort from LOWEST risk_score (Safest) to HIGHEST
    scored.sort(key=lambda x: (x["risk_score"], x["collisions_along_route"]))

    worst_risk = max(r["risk_score"] for r in scored)
    best_risk = scored[0]["risk_score"]
    risk_reduction = round((worst_risk - best_risk) / max(worst_risk, 1.0) * 100, 1) if len(scored) > 1 else 0.0

    for idx, r in enumerate(scored):
        r["rank"] = idx + 1
        r["is_safest"] = idx == 0
        if idx == 0:
            r["label"] = "SAFEST ROUTE"
            r["tier"] = "low"
        elif idx == len(scored) - 1 and len(scored) > 1:
            r["label"] = "HIGHER RISK ALT"
            r["tier"] = "critical" if r["risk_score"] >= 62 else "high"
        else:
            r["label"] = "BALANCED ALT"
            r["tier"] = "moderate"

    return {
        "origin": {"latitude": round(start_lat, 5), "longitude": round(start_lon, 5)},
        "destination": {"latitude": round(end_lat, 5), "longitude": round(end_lon, 5)},
        "conditions": {"vehicle_mode": vehicle_mode, "is_night": is_night, "is_rain": is_rain},
        "risk_reduction_pct": risk_reduction,
        "route_count": len(scored),
        "routes": scored,
    }
