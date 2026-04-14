from read_data import read_locations_data
from proceess_data import segment_trajectories
JSON_PATH = "public_lev_1/locations.json"
locations_df = read_locations_data(JSON_PATH)
config = {
    "lat_col": "lat",
    "lon_col": "lng",
    "time_col": "timestamp",
    "user_col": "user_id",

    # Core parameters
    "dist_threshold_km": 2,        # 200 meters
    "time_threshold_sec": 20 * 60,   # 20 minutes
    "min_points_per_stay": 2
}
segments = segment_trajectories(locations_df, config)
segments.to_csv("segments_output.csv", index=False)
print(locations_df.head())
print(segments)
segments.to_csv("segments_output.csv", index=False)