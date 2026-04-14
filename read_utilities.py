import pandas as pd
from typing import Union, Dict, Any, Optional


def json_to_dataframe(
    data: Union[str, list],
    schema: Optional[Dict[str, Any]] = None,
    rename_map: Optional[Dict[str, str]] = None,
    parse_dates: Optional[list] = None,
    drop_invalid: bool = True
) -> pd.DataFrame:
    """
    Convert a JSON (file path or list of dicts) into a pandas DataFrame.

    Parameters
    ----------
    data : str | list
        Path to JSON file OR already loaded list of dicts.
    schema : dict, optional
        Dict of column_name -> dtype (e.g., {"lat": float, "timestamp": "datetime64[ns]"}).
    rename_map : dict, optional
        Dict to rename columns (e.g., {"lng": "longitude"}).
    parse_dates : list, optional
        List of columns to parse as datetime.
    drop_invalid : bool
        Whether to drop rows with invalid type casting.

    Returns
    -------
    pd.DataFrame
    """

    if isinstance(data, str):
        df = pd.read_json(data)
    else:
        df = pd.DataFrame(data)

    if rename_map:
        df = df.rename(columns=rename_map)

    if parse_dates:
        for col in parse_dates:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

    if schema:
        for col, dtype in schema.items():
            if col in df.columns:
                try:
                    df[col] = df[col].astype(dtype)
                except Exception:
                    if dtype in [int, float]:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                    elif "datetime" in str(dtype):
                        df[col] = pd.to_datetime(df[col], errors="coerce")

    if drop_invalid:
        df = df.dropna()

    return df


def csv_to_dataframe(
    data: Union[str, Any],
    schema: Optional[Dict[str, Any]] = None,
    rename_map: Optional[Dict[str, str]] = None,
    parse_dates: Optional[list] = None,
    drop_invalid: bool = True,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Convert a CSV path or file-like object into a pandas DataFrame."""
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = pd.read_csv(data, **read_csv_kwargs)

    if rename_map:
        df = df.rename(columns=rename_map)

    if parse_dates:
        for col in parse_dates:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

    if schema:
        for col, dtype in schema.items():
            if col in df.columns:
                try:
                    df[col] = df[col].astype(dtype)
                except Exception:
                    if dtype in [int, float]:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                    elif "datetime" in str(dtype):
                        df[col] = pd.to_datetime(df[col], errors="coerce")

    if drop_invalid:
        df = df.dropna()

    return df


