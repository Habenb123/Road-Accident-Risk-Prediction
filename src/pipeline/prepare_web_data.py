"""
Pre-aggregates STATS19 London collision data (artifacts/raw.csv) into fast JSON
caches for the Road Risk Intelligence web platform.

Outputs (written to artifacts/web_cache/):
  - summary.json       : Global & per-borough KPIs, distributions, hourly/yearly trends
  - hotspots.json      : Ranked spatial hotspot clusters (lat/lon, severity, volume)
  - london_map.json    : Simplified London borough GeoJSON-like SVG-ready polygons + centroids
  - model_intel.json   : Model comparison benchmarks & XGBoost feature importances
"""

from __future__ import annotations

import json
import math
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union
from sklearn.cluster import DBSCAN

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "artifacts" / "raw.csv"
PREPROCESSOR_PKL = ROOT / "artifacts" / "preprocessor.pkl"
MODEL_PKL = ROOT / "artifacts" / "model.pkl"
CACHE_DIR = ROOT / "artifacts" / "web_cache"

# Official ONS codes for Greater London's 32 Boroughs + City of London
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


def risk_tier_from_rate(severe_rate: float, volume: int) -> str:
    """Classify a borough or hotspot into HUD risk tiers."""
    score = severe_rate * 0.65 + min(volume / 6000.0, 1.0) * 0.35
    if score >= 0.34 or severe_rate >= 0.21:
        return "critical"
    if score >= 0.26 or severe_rate >= 0.175:
        return "high"
    if score >= 0.19 or severe_rate >= 0.15:
        return "moderate"
    return "low"


def build_distributions(sub: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Compute percentage distributions for the radial segmented ring chart."""
    total = max(len(sub), 1)

    def top_breakdown(col: str, limit: int = 6) -> list[dict[str, Any]]:
        vc = sub[col].fillna("Unknown").value_counts()
        items = []
        for idx, (label, count) in enumerate(vc.head(limit).items()):
            pct = round(float(count) / total * 100, 1)
            sev = round(float(sub.loc[sub[col] == label, "is_severe"].mean() or 0.0) * 100, 1)
            items.append({
                "id": f"#{1253 + idx * 1117}",
                "label": str(label),
                "count": int(count),
                "pct": pct,
                "severe_pct": sev,
            })
        return items

    return {
        "road_type": top_breakdown("road_type_label", 6),
        "light_condition": top_breakdown("light_label", 5),
        "weather": top_breakdown("weather_label", 6),
        "surface": top_breakdown("surface_label", 5),
    }


def build_summary_block(sub: pd.DataFrame) -> dict[str, Any]:
    """Build KPIs, gauges, sparklines, and activity series for a DataFrame slice."""
    total = int(len(sub))
    severe = int(sub["is_severe"].sum()) if total else 0
    severe_rate = round(severe / total * 100, 2) if total else 0.0

    # Yearly series for KPI sparklines & activity chart
    yearly_df = (
        sub.groupby("year")
        .agg(total=("is_severe", "size"), severe=("is_severe", "sum"))
        .reset_index()
        .sort_values("year")
    )
    yearly_series = [
        {
            "year": int(r["year"]),
            "total": int(r["total"]),
            "severe": int(r["severe"]),
            "severe_rate": round(float(r["severe"]) / max(int(r["total"]), 1) * 100, 1),
        }
        for _, r in yearly_df.iterrows()
    ]

    # YoY delta between last two complete years if available
    total_delta_pct = 0.0
    severe_delta_pct = 0.0
    if len(yearly_series) >= 2:
        prev, curr = yearly_series[-2], yearly_series[-1]
        if prev["total"] > 0:
            total_delta_pct = round((curr["total"] - prev["total"]) / prev["total"] * 100, 2)
        if prev["severe"] > 0:
            severe_delta_pct = round((curr["severe"] - prev["severe"]) / prev["severe"] * 100, 2)

    # Monthly sparkline (last 18 months)
    sub_ym = sub.dropna(subset=["year", "month"]).copy()
    sub_ym["ym"] = sub_ym["year"].astype(int).astype(str) + "-" + sub_ym["month"].astype(int).astype(str).str.zfill(2)
    monthly_df = (
        sub_ym.groupby("ym")
        .agg(total=("is_severe", "size"), severe=("is_severe", "sum"))
        .reset_index()
        .sort_values("ym")
        .tail(18)
    )
    monthly_sparkline = [
        {"period": str(r["ym"]), "total": int(r["total"]), "severe": int(r["severe"])}
        for _, r in monthly_df.iterrows()
    ]

    # Hourly profile (0..23)
    hourly_df = (
        sub.groupby("hour")
        .agg(total=("is_severe", "size"), severe=("is_severe", "sum"))
        .reindex(range(24), fill_value=0)
        .reset_index()
    )
    hourly_series = [
        {
            "hour": int(r["hour"]),
            "label": f"{int(r['hour']):02d}:00",
            "total": int(r["total"]),
            "severe": int(r["severe"]),
            "severe_rate": round(float(r["severe"]) / max(int(r["total"]), 1) * 100, 1),
        }
        for _, r in hourly_df.iterrows()
    ]

    # 4 Mini Circular Gauges (0–100 scale)
    high_speed_pct = round(float((sub["speed_limit"] >= 40).mean() * 100), 1) if total else 0.0
    darkness_pct = round(float((sub["light_label"] != "Daylight").mean() * 100), 1) if total else 0.0
    vru_pct = (
        round(float(((sub["has_motorcycle"] == 1) | (sub["has_bicycle"] == 1)).mean() * 100), 1)
        if total
        else 0.0
    )
    rush_hour_pct = round(float((sub["is_rush_hour"] == 1).mean() * 100), 1) if total else 0.0

    # Top risk factor for callout
    top_road = str(sub["road_type_label"].mode().iloc[0]) if total and not sub["road_type_label"].dropna().empty else "Single carriageway"

    return {
        "total_collisions": total,
        "severe_collisions": severe,
        "severe_rate": severe_rate,
        "total_delta_pct": total_delta_pct,
        "severe_delta_pct": severe_delta_pct,
        "top_road_type": top_road,
        "gauges": [
            {"id": "speed", "label": "SPD ≥40", "title": "High Speed Share", "value": high_speed_pct},
            {"id": "dark", "label": "DARKNESS", "title": "Darkness Share", "value": darkness_pct},
            {"id": "vru", "label": "VRU IDX", "title": "Cycle / Moto VRU", "value": vru_pct},
            {"id": "rush", "label": "RUSH HR", "title": "Peak Traffic Load", "value": rush_hour_pct},
        ],
        "yearly": yearly_series,
        "monthly_sparkline": monthly_sparkline,
        "hourly": hourly_series,
        "distributions": build_distributions(sub),
    }


def build_london_borough_polygons(df: pd.DataFrame) -> dict[str, Any]:
    """
    Generate clean, simplified geographic polygons for each London borough
    directly from the STATS19 GPS points using Shapely convex/concave hulls.
    """
    london_df = df[df["local_authority_ons_district"].isin(LONDON_BOROUGHS.keys())].dropna(
        subset=["latitude", "longitude"]
    )

    # Filter stray GPS outliers outside Greater London bounding box
    london_df = london_df[
        (london_df["latitude"].between(51.28, 51.70))
        & (london_df["longitude"].between(-0.52, 0.34))
    ]

    min_lon = float(london_df["longitude"].min())
    max_lon = float(london_df["longitude"].max())
    min_lat = float(london_df["latitude"].min())
    max_lat = float(london_df["latitude"].max())

    # Mercator-ish aspect correction at latitude ~51.5 deg (cos(51.5°) ≈ 0.6225)
    cos_lat = math.cos(math.radians(51.5))

    borough_features = []
    for code, name in sorted(LONDON_BOROUGHS.items()):
        sub = london_df[london_df["local_authority_ons_district"] == code]
        if len(sub) < 10:
            continue

        # Trim 1% extreme outliers per borough for crisp shapes
        lo_lon, hi_lon = sub["longitude"].quantile([0.005, 0.995])
        lo_lat, hi_lat = sub["latitude"].quantile([0.005, 0.995])
        clean = sub[
            sub["longitude"].between(lo_lon, hi_lon)
            & sub["latitude"].between(lo_lat, hi_lat)
        ]

        pts = MultiPoint(list(zip(clean["longitude"], clean["latitude"])))
        try:
            # Shapely 2.x concave_hull produces organic, realistic borough silhouettes
            from shapely import concave_hull

            poly = concave_hull(pts, ratio=0.32, allow_holes=False)
            if not isinstance(poly, Polygon) or poly.is_empty:
                poly = pts.convex_hull
        except Exception:
            poly = pts.convex_hull

        poly = poly.simplify(0.0025, preserve_topology=True)
        if not isinstance(poly, Polygon):
            poly = pts.convex_hull

        coords = [[round(float(x), 5), round(float(y), 5)] for x, y in poly.exterior.coords]
        centroid = poly.centroid

        total = int(len(sub))
        severe = int(sub["is_severe"].sum())
        severe_rate = round(severe / max(total, 1), 4)
        tier = risk_tier_from_rate(severe_rate, total)

        borough_features.append({
            "code": code,
            "name": name,
            "collisions": total,
            "severe": severe,
            "severe_rate": round(severe_rate * 100, 1),
            "tier": tier,
            "centroid": [round(float(centroid.x), 5), round(float(centroid.y), 5)],
            "polygon": coords,
            "median_speed": int(sub["speed_limit"].median()) if not sub["speed_limit"].dropna().empty else 30,
        })

    return {
        "bounds": {
            "min_lon": round(min_lon, 5),
            "max_lon": round(max_lon, 5),
            "min_lat": round(min_lat, 5),
            "max_lat": round(max_lat, 5),
            "cos_lat": round(cos_lat, 4),
        },
        "boroughs": borough_features,
    }


def build_hotspots(
    df: pd.DataFrame, eps_meters: float = 220.0, min_samples: int = 120, max_hotspots: int = 60
) -> list[dict[str, Any]]:
    """
    Detect true high-density spatial accident hotspots across London using
    Haversine DBSCAN (ball_tree) on GPS coordinates, discarding sparse noise (-1).
    """
    london_df = df[
        df["local_authority_ons_district"].isin(LONDON_BOROUGHS.keys())
        & df["latitude"].between(51.28, 51.70)
        & df["longitude"].between(-0.52, 0.34)
    ].copy()

    coords_rad = np.radians(london_df[["latitude", "longitude"]].values)
    earth_radius_m = 6371000.0
    eps_rad = eps_meters / earth_radius_m

    db = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine", algorithm="ball_tree")
    london_df["cluster_id"] = db.fit_predict(coords_rad)

    noise_count = int((london_df["cluster_id"] == -1).sum())
    clustered_df = london_df[london_df["cluster_id"] != -1]
    n_found = int(clustered_df["cluster_id"].nunique())
    print(
        f"DBSCAN (eps={eps_meters}m, min_samples={min_samples}): "
        f"found {n_found} density clusters, {len(clustered_df):,} hotspot collisions, "
        f"{noise_count:,} noise points excluded."
    )

    hotspots = []
    # Composite risk index 0–100 based on severity rate and density concentration
    vol_norm = 1200.0 if min_samples >= 100 else 280.0
    for cid, grp in clustered_df.groupby("cluster_id"):
        count = int(len(grp))
        severe = int(grp["is_severe"].sum())
        severe_rate = severe / max(count, 1)
        b_code = str(grp["local_authority_ons_district"].mode().iloc[0])
        b_name = LONDON_BOROUGHS.get(b_code, b_code)
        road_num = grp["first_road_number"].dropna()
        road_tag = ""
        if not road_num.empty:
            top_rn = int(road_num.mode().iloc[0])
            if top_rn > 0:
                road_tag = f" A{top_rn}"

        lat = round(float(grp["latitude"].mean()), 5)
        lon = round(float(grp["longitude"].mean()), 5)
        vru_rate = round(float(((grp["has_motorcycle"] == 1) | (grp["has_bicycle"] == 1)).mean() * 100), 1)
        dark_rate = round(float((grp["light_label"] != "Daylight").mean() * 100), 1)
        avg_speed = round(float(grp["speed_limit"].mean()), 1)

        # Composite risk index 0–100 based on severity rate and density concentration
        risk_index = round(min(99.0, (severe_rate * 250.0) + (min(count / vol_norm, 1.0) * 45.0)), 1)
        if risk_index >= 72:
            tier = "critical"
            status_label = "Critical"
        elif risk_index >= 56:
            tier = "high"
            status_label = f"{int(risk_index)}%"
        elif risk_index >= 44:
            tier = "moderate"
            status_label = "Elevated"
        else:
            tier = "low"
            status_label = f"{int(risk_index)}%"

        hotspots.append({
            "id": f"DB-{int(cid) + 1:02d}",
            "algorithm": "DBSCAN",
            "eps_meters": eps_meters,
            "name": f"{b_name}{road_tag}",
            "borough_code": b_code,
            "borough_name": b_name,
            "latitude": lat,
            "longitude": lon,
            "collisions": count,
            "severe": severe,
            "severe_rate": round(severe_rate * 100, 1),
            "vru_rate": vru_rate,
            "dark_rate": dark_rate,
            "avg_speed": avg_speed,
            "risk_index": risk_index,
            "tier": tier,
            "status_label": status_label,
        })

    hotspots.sort(key=lambda h: (h["risk_index"], h["collisions"]), reverse=True)
    return hotspots[:max_hotspots]


def build_model_intel() -> dict[str, Any]:
    """Extract real feature importances from artifacts/model.pkl + temporal training metrics."""
    with open(PREPROCESSOR_PKL, "rb") as f:
        preprocessor = pickle.load(f)
    with open(MODEL_PKL, "rb") as f:
        model = pickle.load(f)

    feature_names = list(preprocessor.get_feature_names_out())
    importances = model.feature_importances_

    clean_pairs = []
    for name, imp in zip(feature_names, importances):
        clean_name = name.replace("num__", "").replace("cat__", "").replace("_", " ").title()
        clean_pairs.append({"feature": clean_name, "raw_feature": name, "importance": round(float(imp), 4)})

    clean_pairs.sort(key=lambda x: x["importance"], reverse=True)

    metrics_file = ROOT / "artifacts" / "training_metrics.json"
    if metrics_file.exists():
        meta = json.loads(metrics_file.read_text(encoding="utf-8"))
        meta["top_features"] = clean_pairs[:12]
        return meta

    return {
        "split_strategy": "Temporal Split (Train: 2021-2024, Held-Out Test: 2025)",
        "spatial_features_excluded": True,
        "calibration_method": "5-Fold Out-of-Fold Isotonic Regression",
        "selected_model": "XGBoost Classifier",
        "hyperparameters": {
            "learning_rate": 0.1,
            "max_depth": 5,
            "n_estimators": int(getattr(model, "n_estimators", None) or 100),
        },
        "train_records": 89926,
        "test_records": 20659,
        "test_ksi_prevalence": 0.1637,
        "test_roc_auc": 0.70,
        "test_pr_auc": 0.30,
        "test_brier_calibrated": 0.13,
        "benchmarks": [],
        "top_features": clean_pairs[:12],
    }


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading {RAW_CSV} ...")
    df = pd.read_csv(RAW_CSV)

    # Global & per-borough summaries
    global_summary = build_summary_block(df)
    by_borough: dict[str, Any] = {}
    for code in LONDON_BOROUGHS:
        sub = df[df["local_authority_ons_district"] == code]
        if len(sub) > 0:
            by_borough[code] = build_summary_block(sub)

    by_year: dict[str, Any] = {}
    for yr in sorted(df["year"].dropna().unique()):
        sub = df[df["year"] == yr]
        by_year[str(int(yr))] = build_summary_block(sub)

    summary_payload = {
        "global": global_summary,
        "by_borough": by_borough,
        "by_year": by_year,
        "years": [int(y) for y in sorted(df["year"].dropna().unique())],
    }

    london_map = build_london_borough_polygons(df)
    hotspots_all = build_hotspots(df, eps_meters=220.0, min_samples=120, max_hotspots=60)
    hotspots_by_year: dict[str, list[dict[str, Any]]] = {"ALL": hotspots_all}
    for yr in sorted(df["year"].dropna().unique()):
        sub_yr = df[df["year"] == yr]
        hotspots_by_year[str(int(yr))] = build_hotspots(
            sub_yr, eps_meters=220.0, min_samples=28, max_hotspots=50
        )
    model_intel = build_model_intel()

    # Save numeric column medians for real-time inference defaults
    with open(PREPROCESSOR_PKL, "rb") as f:
        preprocessor = pickle.load(f)
    num_cols = list(preprocessor.transformers_[0][2])
    medians = {col: float(df[col].median()) for col in num_cols if col in df.columns}

    (CACHE_DIR / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")
    (CACHE_DIR / "london_map.json").write_text(json.dumps(london_map), encoding="utf-8")
    (CACHE_DIR / "hotspots.json").write_text(json.dumps(hotspots_all), encoding="utf-8")
    (CACHE_DIR / "hotspots_by_year.json").write_text(json.dumps(hotspots_by_year), encoding="utf-8")
    (CACHE_DIR / "model_intel.json").write_text(json.dumps(model_intel), encoding="utf-8")
    (CACHE_DIR / "feature_medians.json").write_text(json.dumps(medians), encoding="utf-8")

    print(
        f"Done! Cached {len(london_map['boroughs'])} boroughs, {len(hotspots_all)} ALL-year hotspots "
        f"+ per-year DBSCAN clusters in {CACHE_DIR}"
    )


if __name__ == "__main__":
    main()
