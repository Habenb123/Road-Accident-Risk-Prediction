from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class WeatherCondition(str, Enum):
    FINE = "Fine (no high winds)"
    RAIN = "Raining (no high winds)"
    SNOW = "Snowing (no high winds)"
    RAIN_WIND = "Raining + high winds"
    FOG = "Fog or mist"
    UNKNOWN = "Unknown"


class RoadType(str, Enum):
    SINGLE = "Single carriageway"
    DUAL = "Dual carriageway"
    ROUNDABOUT = "Roundabout"
    ONE_WAY = "One way street"
    SLIP_ROAD = "Slip road"


class LightCondition(str, Enum):
    DAYLIGHT = "Daylight"
    DARK_LIT = "Darkness - lights lit"
    DARK_UNLIT = "Darkness - lights unlit"
    DARK_NO_LIGHT = "Darkness - no lighting"


# ==========================================================
# PYDANTIC INPUT SCHEMA (Strict Validation)
# ==========================================================
class AccidentRiskInput(BaseModel):
    latitude: float = Field(
        ...,
        ge=49.8,
        le=60.9,
        description="Latitude within UK bounds (49.8 to 60.9)",
        json_schema_extra={"example": 51.5074},
    )
    longitude: float = Field(
        ...,
        ge=-8.6,
        le=1.8,
        description="Longitude within UK bounds (-8.6 to 1.8)",
        json_schema_extra={"example": -0.1278},
    )
    speed_limit: int = Field(
        ...,
        description="Speed limit in mph (20, 30, 40, 50, 60, 70)",
        json_schema_extra={"example": 30},
    )
    hour_of_day: int = Field(
        ...,
        ge=0,
        le=23,
        description="Hour of collision (0 to 23)",
        json_schema_extra={"example": 18},
    )
    is_weekend: bool = Field(
        default=False,
        description="Whether it is Saturday or Sunday",
        json_schema_extra={"example": False},
    )
    weather: WeatherCondition = Field(
        default=WeatherCondition.FINE,
        description="Weather conditions",
    )
    road_type: RoadType = Field(
        default=RoadType.SINGLE,
        description="Type of road structure",
    )
    light_condition: LightCondition = Field(
        default=LightCondition.DAYLIGHT,
        description="Lighting environment",
    )
    has_pedestrian: bool = Field(
        default=False,
        description="Involvement of pedestrians (Vulnerable Road User)",
    )
    has_motorcycle: bool = Field(
        default=False,
        description="Involvement of motorcycles (Vulnerable Road User)",
    )

    # Custom Pydantic validator for standard UK speed limits
    @field_validator("speed_limit")
    @classmethod
    def validate_uk_speed_limit(cls, value: int) -> int:
        valid_speeds = [20, 30, 40, 50, 60, 70]
        if value not in valid_speeds:
            raise ValueError(
                f"Invalid speed limit: {value}. Standard UK limits are {valid_speeds}"
            )
        return value


# ==========================================================
# PYDANTIC OUTPUT SCHEMA (Structured Response)
# ==========================================================
class RiskPredictionOutput(BaseModel):
    risk_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability of severe/fatal collision (0.0 to 1.0)",
    )
    risk_level: str = Field(
        ..., description="Risk category: Low, Moderate, High, or Critical"
    )
    primary_risk_factors: List[str] = Field(
        ..., description="Top drivers elevating the predicted risk"
    )
    is_hotspot_area: bool = Field(
        ..., description="Indicates if location is within a high-density cluster"
    )


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
