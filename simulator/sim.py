import numpy as np
import pandas as pd


def detect_pit_laps(df_driver: pd.DataFrame) -> list[int]:
    """Pit stop if PitInTime or PitOutTime exists."""
    box = df_driver[(~df_driver["PitInTime"].isna()) | (~df_driver["PitOutTime"].isna())]
    laps = sorted(box["LapNumber"].dropna().astype(int).unique().tolist())
    return laps


def build_cumulative(df_all: pd.DataFrame) -> pd.DataFrame:
    df = df_all.copy()
    df["CumTime"] = df.groupby("Driver")["LapTimeSeconds"].cumsum()
    return df


def leader_driver(df_all: pd.DataFrame) -> str:
    last = df_all.groupby("Driver").tail(1)
    winner = last.sort_values("CumTime").iloc[0]["Driver"]
    return str(winner)


def add_gap_to_leader(df_all: pd.DataFrame, leader: str) -> pd.DataFrame:
    df = df_all.copy()
    leader_df = df[df["Driver"] == leader][["LapNumber", "CumTime"]].rename(
        columns={"CumTime": "LeaderCumTime"}
    )
    df = df.merge(leader_df, on="LapNumber", how="left")
    df["GapToLeader"] = df["CumTime"] - df["LeaderCumTime"]
    return df


def estimate_clean_lap_time(df_driver: pd.DataFrame, around_lap: int, window: int = 5) -> float:
    lo = max(int(around_lap) - window, int(df_driver["LapNumber"].min()))
    hi = min(int(around_lap) + window, int(df_driver["LapNumber"].max()))
    near = df_driver[(df_driver["LapNumber"] >= lo) & (df_driver["LapNumber"] <= hi)].copy()

    # Exclude pit laps
    near = near[(near["PitInTime"].isna()) & (near["PitOutTime"].isna())]
    med = near["LapTimeSeconds"].median()
    if np.isnan(med):
        fallback = df_driver[(df_driver["PitInTime"].isna()) & (df_driver["PitOutTime"].isna())][
            "LapTimeSeconds"
        ].median()
        return float(fallback)
    return float(med)


def apply_pit_shift_mvp(df_driver: pd.DataFrame, stop_lap: int, shift: int) -> tuple[pd.DataFrame, dict]:
    """
    MVP: move pit-loss from original in/out laps to shifted in/out laps.
    """
    df = df_driver.copy()
    stop_lap = int(stop_lap)
    shift = int(shift)

    if shift == 0:
        return df, {"pit_loss": 0.0, "note": "No shift applied.", "new_stop_lap": stop_lap}

    new_stop = stop_lap + shift
    lap_min = int(df["LapNumber"].min())
    lap_max = int(df["LapNumber"].max())

    if new_stop < lap_min or new_stop + 1 > lap_max:
        return df, {"pit_loss": np.nan, "note": "Shift outside race lap range.", "new_stop_lap": new_stop}

    inlap = stop_lap
    outlap = stop_lap + 1
    new_inlap = new_stop
    new_outlap = new_stop + 1

    if inlap not in df["LapNumber"].values or outlap not in df["LapNumber"].values:
        return df, {"pit_loss": np.nan, "note": "Original in/out laps not found.", "new_stop_lap": new_stop}

    # Prevent overlap with another pit event (besides the one we are moving)
    existing = set(detect_pit_laps(df))
    existing.discard(inlap)
    existing.discard(outlap)
    if new_inlap in existing or new_outlap in existing:
        return df, {"pit_loss": np.nan, "note": "Shift overlaps another pit event.", "new_stop_lap": new_stop}

    clean_ref = estimate_clean_lap_time(df, around_lap=stop_lap, window=5)

    orig_in = float(df.loc[df["LapNumber"] == inlap, "LapTimeSeconds"].iloc[0])
    orig_out = float(df.loc[df["LapNumber"] == outlap, "LapTimeSeconds"].iloc[0])

    pit_loss = (orig_in + orig_out) - 2.0 * clean_ref
    pit_loss = float(max(pit_loss, 0.0))

    # Remove pit loss at original location
    df.loc[df["LapNumber"] == inlap, "LapTimeSeconds"] = clean_ref
    df.loc[df["LapNumber"] == outlap, "LapTimeSeconds"] = clean_ref

    # Add pit loss at new location (split evenly)
    df.loc[df["LapNumber"] == new_inlap, "LapTimeSeconds"] = (
        df.loc[df["LapNumber"] == new_inlap, "LapTimeSeconds"] + pit_loss / 2.0
    )
    df.loc[df["LapNumber"] == new_outlap, "LapTimeSeconds"] = (
        df.loc[df["LapNumber"] == new_outlap, "LapTimeSeconds"] + pit_loss / 2.0
    )

    meta = {
        "pit_loss": pit_loss,
        "clean_ref": clean_ref,
        "original_stop_lap": stop_lap,
        "new_stop_lap": new_stop,
        "note": "OK",
    }
    return df, meta
