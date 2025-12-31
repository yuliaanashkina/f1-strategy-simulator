import numpy as np
import pandas as pd
import fastf1


def enable_cache(cache_dir: str = ".fastf1_cache") -> None:
    fastf1.Cache.enable_cache(cache_dir)


def to_seconds(td) -> float:
    if pd.isna(td):
        return np.nan
    return float(td.total_seconds())


def clean_race_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Keep only laps with valid LapTime and normalize LapNumber types."""
    df = laps.copy()
    df = df[~df["LapTime"].isna()].copy()
    df["LapNumber"] = df["LapNumber"].astype(int)
    df.sort_values(["Driver", "LapNumber"], inplace=True)
    return df


def compute_lap_seconds(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["LapTimeSeconds"] = out["LapTime"].apply(to_seconds)
    return out


def load_race(year: int, gp_name: str) -> pd.DataFrame:
    """
    Load race session laps via FastF1.
    gp_name examples: "Hungary"
    """
    session = fastf1.get_session(year, gp_name, "R")
    session.load()
    laps = session.laps
    return laps
