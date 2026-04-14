import pandas as pd
from typing import Union, Any

from read_utilities import csv_to_dataframe, json_to_dataframe


def read_status_data(
    data: Union[str, Any],
    drop_invalid: bool = True
) -> pd.DataFrame:
    """Read the status CSV file and normalize its types."""
    return csv_to_dataframe(
        data,
        schema={
            "EventID": int,
            "CitizenID": str,
            "EventType": str,
            "PhysicalActivityIndex": float,
            "SleepQualityIndex": float,
            "EnvironmentalExposureLevel": float,
        },
        parse_dates=["Timestamp"],
        drop_invalid=drop_invalid,
    )


def read_users_data(
    data: Union[str, list],
    drop_invalid: bool = True
) -> pd.DataFrame:
    """Read users JSON data and flatten nested residence fields."""
    df = json_to_dataframe(data, drop_invalid=drop_invalid)

    if "residence" in df.columns:
        residence_df = pd.json_normalize(df["residence"])
        residence_df.columns = [f"residence_{col}" for col in residence_df.columns]
        df = df.drop(columns=["residence"]).reset_index(drop=True)
        df = pd.concat([df, residence_df], axis=1)

    return df


def read_locations_data(
    data: Union[str, list],
    drop_invalid: bool = True
) -> pd.DataFrame:
    """Read locations JSON data into a DataFrame."""
    return json_to_dataframe(data, drop_invalid=drop_invalid)
