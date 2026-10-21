"""
Road Risk Intelligence API Prototype
Demonstrating FastAPI routing, Pydantic data validation, and Uvicorn serving.
"""

import uvicorn
from fastapi import FastAPI, HTTPException, status
from api_prototype.schemas import (
    AccidentRiskInput,
    RiskPredictionOutput,
    HealthResponse,
    LightCondition,
)

# Initialize FastAPI App
app = FastAPI(
    title="Road Risk Intelligence API",
    description="Machine Learning & Geospatial API for road collision risk scoring and hotspot analysis.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


@app.get(
    "/",
    response_model=HealthResponse,
    tags=["System Health"],
    summary="Service Health Check",
)
def root_health_check():
    """
    Returns the operational status of the Road Risk API.
    """
    return HealthResponse(
        status="healthy",
        service="Road Risk Intelligence API",
        version="1.0.0",
    )


@app.post(
    "/api/v1/predict-risk",
    response_model=RiskPredictionOutput,
    status_code=status.HTTP_200_OK,
    tags=["Risk Prediction"],
    summary="Predict Road Accident Risk Score",
)
def predict_accident_risk(payload: AccidentRiskInput):
    """
    Accepts validated collision & environmental factors via Pydantic,
    evaluates risk, and returns a structured probability score.
    """
    try:
        # Base collision severity risk
        base_risk = 0.10
        risk_factors = []

        # 1. High Speed Limit Factor
        if payload.speed_limit >= 50:
            base_risk += 0.25
            risk_factors.append(f"High speed zone ({payload.speed_limit} mph)")

        # 2. Darkness / Poor Lighting Factor
        if payload.light_condition in [
            LightCondition.DARK_UNLIT,
            LightCondition.DARK_NO_LIGHT,
        ]:
            base_risk += 0.20
            risk_factors.append("Unlit darkness conditions")

        # 3. Vulnerable Road Users (Pedestrians & Motorcycles)
        if payload.has_pedestrian:
            base_risk += 0.20
            risk_factors.append("Pedestrian exposure (VRU)")
        if payload.has_motorcycle:
            base_risk += 0.15
            risk_factors.append("Motorcycle involvement (VRU)")

        # 4. Rush Hour Traffic
        if payload.hour_of_day in [7, 8, 9, 16, 17, 18] and not payload.is_weekend:
            base_risk += 0.10
            risk_factors.append("Peak rush-hour traffic window")

        # Bound score between 0.05 and 0.98
        final_score = min(max(base_risk, 0.05), 0.98)

        # Map to qualitative risk levels
        if final_score < 0.25:
            risk_level = "Low"
        elif final_score < 0.50:
            risk_level = "Moderate"
        elif final_score < 0.75:
            risk_level = "High"
        else:
            risk_level = "Critical"

        # Mock spatial hotspot detection (Central London bounding check)
        is_hotspot = (
            51.48 <= payload.latitude <= 51.55
            and -0.18 <= payload.longitude <= -0.05
        )

        return RiskPredictionOutput(
            risk_score=round(final_score, 2),
            risk_level=risk_level,
            primary_risk_factors=risk_factors
            if risk_factors
            else ["Normal baseline operating conditions"],
            is_hotspot_area=is_hotspot,
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}",
        )


if __name__ == "__main__":
    # Uvicorn programmatically running the FastAPI application
    uvicorn.run("api_prototype.main:app", host="127.0.0.1", port=8000, reload=True)
