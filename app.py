import numpy as np
import pandas as pd
import streamlit as st

from simulator.data import enable_cache, load_race, clean_race_laps, compute_lap_seconds
from simulator.sim import (
    detect_pit_laps,
    build_cumulative,
    leader_driver,
    add_gap_to_leader,
    apply_pit_shift_mvp,
)
from viz.plots import plot_gap_timeline

st.set_page_config(page_title="F1 Strategy Simulator", layout="wide")
st.title("F1 Alternate-Universe Strategy Simulator")
st.caption("Hungary 2023 — Norris vs Piastri vs Hamilton (pit shift MVP)")

enable_cache(".fastf1_cache")

DRIVERS = ["NOR", "PIA", "HAM"]

@st.cache_data(show_spinner=True)
def load_data():
    laps = load_race(2023, "Hungary")
    laps = clean_race_laps(laps)
    laps = compute_lap_seconds(laps)
    return laps

laps = load_data()
laps_focus = laps[laps["Driver"].isin(DRIVERS)].copy()

laps_focus = build_cumulative(laps_focus)
leader = leader_driver(laps_focus)
laps_focus = add_gap_to_leader(laps_focus, leader)

pit_by_driver = {d: detect_pit_laps(laps_focus[laps_focus["Driver"] == d]) for d in DRIVERS}

st.sidebar.header("Race")
st.sidebar.write("**2023 Hungarian GP (Race)**")
st.sidebar.write(f"Leader (from timing): **{leader}**")

tab1, tab2 = st.tabs(["Baseline", "Counterfactual"])

with tab1:
    st.subheader("Baseline gap-to-leader")
    fig = plot_gap_timeline(
        df_gap=laps_focus,
        drivers=DRIVERS,
        title="Hungary 2023 — Actual gap to leader",
        pit_markers=pit_by_driver,
    )
    st.plotly_chart(fig, use_container_width=True)

    cols = st.columns(3)
    for i, d in enumerate(DRIVERS):
        with cols[i]:
            st.metric(f"{d} pit stops detected", value=len(pit_by_driver[d]))
            st.caption(f"Pit laps: {pit_by_driver[d]}")

with tab2:
    st.subheader("Shift a pit stop (MVP)")
    drv = st.selectbox("Driver", DRIVERS, index=0)
    stops = pit_by_driver[drv]

    if len(stops) == 0:
        st.warning("No pit stops detected for this driver.")
        st.stop()

    stop_idx = st.selectbox("Which stop?", list(range(1, len(stops) + 1)), index=0)
    chosen_stop_lap = stops[stop_idx - 1]
    shift = st.slider("Shift by laps", -2, 2, -1, 1)

    df_drv_actual = laps_focus[laps_focus["Driver"] == drv].copy()
    df_drv_sim, meta = apply_pit_shift_mvp(df_drv_actual, chosen_stop_lap, shift)

    if isinstance(meta.get("pit_loss"), float) and np.isnan(meta["pit_loss"]):
        st.error(meta.get("note", "Simulation failed."))
        st.stop()

    df_sim_all = laps_focus.copy()
    df_sim_all.loc[df_sim_all["Driver"] == drv, "LapTimeSeconds"] = df_drv_sim["LapTimeSeconds"].values

    # rebuild cumtime + gaps for simulated dataset
    df_sim_all = build_cumulative(df_sim_all.drop(columns=["CumTime", "LeaderCumTime", "GapToLeader"], errors="ignore"))
    df_sim_all = add_gap_to_leader(df_sim_all, leader)

    overlay = {drv: df_sim_all[df_sim_all["Driver"] == drv][["LapNumber", "GapToLeader"]].copy()}

    fig2 = plot_gap_timeline(
        df_gap=laps_focus,
        drivers=DRIVERS,
        title=f"{drv} stop {stop_idx}: lap {chosen_stop_lap} → {chosen_stop_lap + shift}",
        pit_markers=pit_by_driver,
        overlay=overlay,
    )
    st.plotly_chart(fig2, use_container_width=True)

    last_actual = laps_focus[laps_focus["Driver"] == drv].sort_values("LapNumber").tail(1)["CumTime"].iloc[0]
    last_sim = df_sim_all[df_sim_all["Driver"] == drv].sort_values("LapNumber").tail(1)["CumTime"].iloc[0]
    delta_time = last_sim - last_actual

    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated pit loss moved (s)", value=f"{meta.get('pit_loss', 0.0):.2f}")
    c2.metric("Finish time delta (s)", value=f"{delta_time:+.2f}")
    c3.metric("New stop lap", value=int(meta.get("new_stop_lap", chosen_stop_lap)))
