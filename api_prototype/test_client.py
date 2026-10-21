"""
Test client script to demonstrate requests against the Road Risk Intelligence API.
Demonstrates:
1. Healthcheck request
2. Valid prediction payload (Pydantic validation succeeds)
3. Invalid payload (Pydantic validation blocks request with 422 Unprocessable Entity)
"""

import json
import urllib.request
import urllib.error

BASE_URL = "http://127.0.0.1:8000"


def test_health():
    print("\n--- 1. Testing GET / (Health Check) ---")
    req = urllib.request.Request(f"{BASE_URL}/", method="GET")
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
        print(f"Status: {resp.status}")
        print("Response:", json.dumps(data, indent=2))


def test_valid_prediction():
    print("\n--- 2. Testing POST /api/v1/predict-risk (Valid Payload) ---")
    valid_payload = {
        "latitude": 51.5074,
        "longitude": -0.1278,
        "speed_limit": 50,
        "hour_of_day": 18,
        "is_weekend": False,
        "weather": "Raining (no high winds)",
        "road_type": "Single carriageway",
        "light_condition": "Darkness - lights unlit",
        "has_pedestrian": True,
        "has_motorcycle": False,
    }

    req = urllib.request.Request(
        f"{BASE_URL}/api/v1/predict-risk",
        data=json.dumps(valid_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
        print(f"Status: {resp.status}")
        print("Response:", json.dumps(data, indent=2))


def test_invalid_pydantic_validation():
    print("\n--- 3. Testing POST /api/v1/predict-risk (Invalid Speed Limit & Out-of-Bounds Latitude) ---")
    invalid_payload = {
        "latitude": 99.999,  # Out of UK bounds (ge=49.8, le=60.9)
        "longitude": -0.1278,
        "speed_limit": 35,  # Non-standard UK limit (validator rejects)
        "hour_of_day": 25,  # Invalid hour
        "is_weekend": False,
        "weather": "Fine (no high winds)",
        "road_type": "Single carriageway",
        "light_condition": "Daylight",
        "has_pedestrian": False,
        "has_motorcycle": False,
    }

    req = urllib.request.Request(
        f"{BASE_URL}/api/v1/predict-risk",
        data=json.dumps(invalid_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        urllib.request.urlopen(req)
    except urllib.error.HTTPError as e:
        print(f"Status: {e.code} (Pydantic caught invalid inputs before server execution)")
        error_detail = json.loads(e.read().decode())
        print("Pydantic Validation Errors:")
        for err in error_detail.get("detail", []):
            field = " -> ".join(str(loc) for loc in err.get("loc", []))
            print(f" • [{field}]: {err.get('msg')}")


if __name__ == "__main__":
    print("Executing API Prototype Verification Tests...")
    try:
        test_health()
        test_valid_prediction()
        test_invalid_pydantic_validation()
    except urllib.error.URLError:
        print("\n[!] Could not connect to http://127.0.0.1:8000. Make sure the Uvicorn server is running first!")
