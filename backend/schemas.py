from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class WeatherCondition(str, Enum):
    FINE = "Fine (no high winds)"
    RAIN = "Raining (no high winds)"
    FINE_WIND = "Fine + high winds"
    RAIN_WIND = "Raining + high winds"
    SNOW = "Snowing (no high winds)"
    FOG = "Fog or mist"
    UNKNOWN = "Unknown"


class RoadType(str, Enum):
    SINGLE = "Single carriageway"
    DUAL = "Dual carriageway"
    ROUNDABOUT = "Roundabout"
    ONE_WAY = "One way street"
    SLIP_ROAD = "Slip road"
    UNKNOWN = "Unknown"


class LightCondition(str, Enum):
    DAYLIGHT = "Daylight"
    DARK_LIT = "Darkness - lights lit"
    DARK_UNLIT = "Darkness - lights unlit"
    DARK_NO_LIGHT = "Darkness - no lighting"
    DARK_UNKNOWN = "Darkness - lighting unknown"


class SurfaceCondition(str, Enum):
    DRY = "Dry"
    WET = "Wet or damp"
    FROST = "Frost or ice"
    SNOW = "Snow"
    FLOOD = "Flood over 3cm"
    UNKNOWN = "Unknown"


class AccidentRiskInput(BaseModel):
    latitude: float = Field(51.5074, ge=49.8, le=60.9)
    longitude: float = Field(-0.1278, ge=-8.6, le=1.8)
    speed_limit: int = Field(30, description="UK speed limit in mph")
    hour_of_day: int = Field(18, ge=0, le=23)
    month: int = Field(11, ge=1, le=12)
    day_of_week: str = Field("Friday")
    is_weekend: bool = Field(False)
    weather: WeatherCondition = Field(WeatherCondition.FINE)
    road_type: RoadType = Field(RoadType.SINGLE)
    light_condition: LightCondition = Field(LightCondition.DAYLIGHT)
    road_surface: SurfaceCondition = Field(SurfaceCondition.DRY)
    number_of_vehicles: int = Field(2, ge=1, le=15)
    has_motorcycle: bool = Field(False)
    has_bicycle: bool = Field(False)
    has_car: bool = Field(True)
    has_heavy_vehicle: bool = Field(False)

    @field_validator("speed_limit")
    @classmethod
    def validate_uk_speed_limit(cls, value: int) -> int:
        valid_speeds = [20, 30, 40, 50, 60, 70]
        if value not in valid_speeds:
            raise ValueError(f"Invalid speed limit: {value}. Standard UK limits are {valid_speeds}")
        return value


class ShapContribution(BaseModel):
    feature: str
    impact: float
    direction: str


class NearestHotspot(BaseModel):
    id: str
    name: str
    distance_km: float
    tier: str
    collisions: int


class RiskPredictionOutput(BaseModel):
    risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    baseline_rate: float
    relative_risk: float
    primary_risk_factors: List[str]
    shap_contributions: List[ShapContribution]
    is_hotspot_area: bool
    nearest_hotspot: Optional[NearestHotspot] = None


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    model_loaded: bool
    total_records: int
    test_roc_auc: float


class SafeRouteRequest(BaseModel):
    start_lat: float = Field(..., ge=49.8, le=60.9)
    start_lon: float = Field(..., ge=-8.6, le=1.8)
    end_lat: float = Field(..., ge=49.8, le=60.9)
    end_lon: float = Field(..., ge=-8.6, le=1.8)
    vehicle_mode: str = Field("car", description="car, motorcycle, or bicycle")
    is_night: bool = Field(False)
    is_rain: bool = Field(False)


class AgentChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=600)
    latitude: Optional[float] = Field(None, ge=49.8, le=60.9)
    longitude: Optional[float] = Field(None, ge=-8.6, le=1.8)
    radius_m: float = Field(250.0, ge=50.0, le=1000.0)
    model: Optional[str] = Field(None, description="Local Ollama model name, e.g. qwen2.5-coder:3b")
