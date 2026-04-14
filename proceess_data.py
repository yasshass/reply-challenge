import pandas as pd
import numpy as np
from typing import Dict, Any


def haversine_np(lat1, lon1, lat2, lon2):
    """Vectorized Haversine distance (km)."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def add_mobility_features(
    df: pd.DataFrame,
    lat_col: str = "lat",
    lon_col: str = "longitude",
    time_col: str = "timestamp",
    city_col: str = "city",
    user_col: str = "user_id"
) -> pd.DataFrame:
    """
    Add distance, time delta, speed, and city change flag between successive rows.

    Assumes:
    - One row = one location point
    - Data sorted per user by timestamp (will enforce sorting)

    Returns enriched DataFrame.
    """

    df = df.copy()

    # Ensure datetime
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")

    # Sort by user + time
    df = df.sort_values(by=[user_col, time_col])

    # Shift previous values (per user)
    df["prev_lat"] = df.groupby(user_col)[lat_col].shift(1)
    df["prev_lon"] = df.groupby(user_col)[lon_col].shift(1)
    df["prev_time"] = df.groupby(user_col)[time_col].shift(1)
    df["prev_city"] = df.groupby(user_col)[city_col].shift(1)

    df["distance_km"] = haversine_np(
        df["prev_lat"], df["prev_lon"],
        df[lat_col], df[lon_col]
    )

    # --- Time delta ---
    df["time_delta_sec"] = (df[time_col] - df["prev_time"]).dt.total_seconds()

    # --- Speed (km/h) ---
    df["speed_kmh"] = df["distance_km"] / (df["time_delta_sec"] / 3600)

    # --- City change flag ---
    df["city_changed"] = df[city_col] != df["prev_city"]

    # First row per user → no previous
    df.loc[df["prev_time"].isna(), ["distance_km", "time_delta_sec", "speed_kmh"]] = np.nan
    df.loc[df["prev_city"].isna(), "city_changed"] = False

    # Optional: drop helper columns
    df = df.drop(columns=["prev_lat", "prev_lon", "prev_time", "prev_city"])

    return df


def segment_trajectories(
    df: pd.DataFrame,
    config: Dict[str, Any]
) -> pd.DataFrame:
    """
    Segment trajectories into STAY / MOVE.

    Parameters
    ----------
    df : DataFrame
        Must contain user_id, timestamp, lat, lon
    config : dict
        Configuration parameters:
            - lat_col
            - lon_col
            - time_col
            - user_col
            - dist_threshold_km
            - time_threshold_sec
            - min_points_per_stay
            - max_speed_kmh (optional filter)
    
    Returns
    -------
    DataFrame with segment_id, segment_type, stay metadata
    """

    # --- Config ---
    lat_col = config.get("lat_col", "lat")
    lon_col = config.get("lon_col", "longitude")
    time_col = config.get("time_col", "timestamp")
    user_col = config.get("user_col", "user_id")

    dist_th = config.get("dist_threshold_km", 0.2)
    time_th = config.get("time_threshold_sec", 20 * 60)
    min_pts = config.get("min_points_per_stay", 2)

    # --- Prep ---
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.sort_values([user_col, time_col]).reset_index(drop=True)

    results = []
    segment_id = 0

    # --- Process per user ---
    for user, group in df.groupby(user_col):
        group = group.reset_index(drop=True)
        n = len(group)
        i = 0

        while i < n:
            j = i + 1

            # Try to expand a stay window
            while j < n:
                dist = haversine_np(
                    group.loc[i, lat_col],
                    group.loc[i, lon_col],
                    group.loc[j, lat_col],
                    group.loc[j, lon_col]
                )

                if dist > dist_th:
                    break

                j += 1

            # Now check duration
            if j - 1 > i:
                t_start = group.loc[i, time_col]
                t_end = group.loc[j - 1, time_col]
                duration = (t_end - t_start).total_seconds()

                if duration >= time_th and (j - i) >= min_pts:
                    # --- STAY segment ---
                    segment = group.loc[i:j - 1].copy()
                    segment["segment_id"] = segment_id
                    segment["segment_type"] = "STAY"
                    segment["stay_duration_sec"] = duration
                    segment["stay_center_lat"] = segment[lat_col].mean()
                    segment["stay_center_lon"] = segment[lon_col].mean()

                    results.append(segment)

                    segment_id += 1
                    i = j  # jump forward
                    continue

            # --- MOVE point ---
            row = group.loc[i:i].copy()
            row["segment_id"] = segment_id
            row["segment_type"] = "MOVE"
            row["stay_duration_sec"] = np.nan
            row["stay_center_lat"] = np.nan
            row["stay_center_lon"] = np.nan

            results.append(row)

            segment_id += 1
            i += 1

    result_df = pd.concat(results).reset_index(drop=True)

    return result_df