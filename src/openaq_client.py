import json
import random
import time
import urllib.parse
import urllib.request
from urllib.error import HTTPError

import numpy as np
import pandas as pd

BASE_URL = "https://api.openaq.org"

PARAMETER_MAP = {
    "pm25": "pm2_5",
    "pm10": "pm10",
    "no2": "no2",
    "o3": "o3",
    "so2": "so2",
    "co": "co",
    "nh3": "nh3",
    "no": "no",
}

POLLUTANT_COLUMNS = [
    "pm2_5",
    "pm10",
    "co",
    "no2",
    "o3",
    "so2",
    "nh3",
    "no",
]


def _build_url(path, params):
    query = urllib.parse.urlencode(params)
    return f"{BASE_URL}{path}?{query}"


def _fetch_json(url, api_key=None, timeout=30, retries=3, backoff_seconds=1.5):
    request = urllib.request.Request(url)
    request.add_header("Accept", "application/json")
    if api_key:
        request.add_header("X-API-Key", api_key)

    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code != 429 or attempt >= retries:
                raise
            time.sleep(backoff_seconds * (2 ** attempt))

    return {}


def fetch_locations(
    api_key,
    coordinates=None,
    radius=25000,
    iso=None,
    limit=100,
    page=1,
    timeout=30,
):
    params = {
        "limit": limit,
        "page": page,
    }
    if coordinates:
        params["coordinates"] = coordinates
        params["radius"] = radius
    if iso:
        params["iso"] = iso
    url = _build_url("/v3/locations", params)
    payload = _fetch_json(url, api_key=api_key, timeout=timeout)
    return payload.get("results", [])


def fetch_sensor_measurements(api_key, sensor_id, limit=50, timeout=30):
    params = {
        "limit": limit,
        "sort_order": "desc",
        "order_by": "datetime",
    }
    url = _build_url(f"/v3/sensors/{sensor_id}/measurements", params)
    payload = _fetch_json(url, api_key=api_key, timeout=timeout)
    return payload.get("results", [])


def fetch_parameters_map(api_key, limit=200, page=1, timeout=30):
    params = {
        "limit": limit,
        "page": page,
    }
    url = _build_url("/v3/parameters", params)
    payload = _fetch_json(url, api_key=api_key, timeout=timeout)

    mapping = {}
    for item in payload.get("results", []):
        param_id = item.get("id")
        name = item.get("name")
        if param_id is not None and name:
            mapping[param_id] = name

    return mapping


def fetch_latest_measurements(api_key, locations, latest_limit=100, timeout=30):
    measurements = []
    for location in locations:
        location_id = location.get("id")
        location_name = location.get("name") or location.get("locality") or str(location_id)
        sensors = location.get("sensors", [])
        for sensor in sensors:
            sensor_id = sensor.get("id")
            if sensor_id is None:
                continue

            parameter = sensor.get("parameter")
            if isinstance(parameter, dict):
                parameter = parameter.get("name") or parameter.get("id")

            if parameter is None and isinstance(sensor.get("name"), str):
                parameter = sensor.get("name").split(" ")[0]

            sensor_results = fetch_sensor_measurements(
                api_key=api_key,
                sensor_id=sensor_id,
                limit=latest_limit,
                timeout=timeout,
            )

            if not sensor_results:
                continue

            latest_item = max(
                sensor_results,
                key=lambda item: (item.get("datetime", {}) or {}).get("utc") or "",
            )

            measurements.append(
                {
                    "location": location_name,
                    "parameter": parameter,
                    "value": latest_item.get("value"),
                    "date": latest_item.get("datetime", {}),
                }
            )

    return measurements


def filter_locations_by_city(locations, city_name):
    if not city_name:
        return locations

    city_lower = city_name.strip().lower()
    filtered = []
    for location in locations:
        name = (location.get("name") or "").lower()
        locality = (location.get("locality") or "").lower()
        if city_lower in name or city_lower in locality:
            filtered.append(location)

    return filtered


def normalize_latest_by_location(results):
    by_location = {}
    for item in results:
        parameter = item.get("parameter")
        column = PARAMETER_MAP.get(parameter)
        if not column:
            continue

        value = item.get("value")
        if value is None:
            continue

        location = item.get("location") or "Unknown"
        date_info = item.get("date", {})
        location_entry = by_location.setdefault(
            location,
            {
                "location": location,
                "datetime_utc": date_info.get("utc") if isinstance(date_info, dict) else None,
            },
        )

        if column not in location_entry:
            location_entry[column] = float(value)

    return list(by_location.values())


def _impute_missing_values(rows):
    medians = {}
    for column in POLLUTANT_COLUMNS:
        values = [row[column] for row in rows if row.get(column) is not None]
        if values:
            medians[column] = float(np.median(values))
        else:
            medians[column] = 0.0

    for row in rows:
        for column, median_value in medians.items():
            if row.get(column) is None:
                row[column] = median_value

    return rows


def _apply_intervention_adjustment(base_row, odd_even, crackers_ban, construction_halt, rng):
    factors = {
        "odd_even": rng.uniform(0.85, 0.95),
        "crackers_ban": rng.uniform(0.70, 0.90),
        "construction_halt": rng.uniform(0.80, 0.95),
    }

    combined_factor = 1.0
    if odd_even:
        combined_factor *= factors["odd_even"]
    if crackers_ban:
        combined_factor *= factors["crackers_ban"]
    if construction_halt:
        combined_factor *= factors["construction_halt"]

    adjusted = base_row.copy()
    for column in POLLUTANT_COLUMNS:
        adjusted[column] = max(0.0, adjusted[column] * combined_factor)

    adjusted["odd_even"] = odd_even
    adjusted["crackers_ban"] = crackers_ban
    adjusted["construction_halt"] = construction_halt

    return adjusted


def build_realtime_dataset(
    location_rows,
    wind_speed=2.5,
    humidity=65.0,
    augmentation_per_location=4,
    seed=42,
):
    base_rows = []
    for row in location_rows:
        base_row = {
            "location": row.get("location", "Unknown"),
            "datetime_utc": row.get("datetime_utc"),
            "wind_speed": wind_speed,
            "humidity": humidity,
        }
        for column in POLLUTANT_COLUMNS:
            base_row[column] = row.get(column)
        base_rows.append(base_row)

    base_rows = _impute_missing_values(base_rows)

    rng = random.Random(seed)
    dataset_rows = []

    for base in base_rows:
        baseline = base.copy()
        baseline["odd_even"] = 0
        baseline["crackers_ban"] = 0
        baseline["construction_halt"] = 0
        dataset_rows.append(baseline)

        for _ in range(augmentation_per_location):
            odd_even = rng.choice([0, 1])
            crackers_ban = rng.choice([0, 1])
            construction_halt = rng.choice([0, 1])
            adjusted = _apply_intervention_adjustment(
                base,
                odd_even,
                crackers_ban,
                construction_halt,
                rng,
            )
            dataset_rows.append(adjusted)

    return pd.DataFrame(dataset_rows)


def build_input_from_dataset(df):
    input_dict = {}
    for column in POLLUTANT_COLUMNS:
        input_dict[column] = float(df[column].median())

    input_dict["wind_speed"] = float(df["wind_speed"].median())
    input_dict["humidity"] = float(df["humidity"].median())

    return input_dict
