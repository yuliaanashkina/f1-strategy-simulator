import plotly.graph_objects as go
import pandas as pd


def plot_gap_timeline(
    df_gap: pd.DataFrame,
    drivers: list[str],
    title: str,
    pit_markers: dict[str, list[int]] | None = None,
    overlay: dict[str, pd.DataFrame] | None = None,
) -> go.Figure:
    fig = go.Figure()

    for drv in drivers:
        sub = df_gap[df_gap["Driver"] == drv]
        fig.add_trace(
            go.Scatter(
                x=sub["LapNumber"],
                y=sub["GapToLeader"],
                mode="lines",
                name=f"{drv} (actual)",
            )
        )

        if overlay and drv in overlay:
            sim = overlay[drv]
            fig.add_trace(
                go.Scatter(
                    x=sim["LapNumber"],
                    y=sim["GapToLeader"],
                    mode="lines",
                    name=f"{drv} (sim)",
                    line=dict(dash="dash"),
                )
            )

        if pit_markers and drv in pit_markers:
            for lap in pit_markers[drv]:
                fig.add_vline(x=lap, line_width=1, line_dash="dot")

    fig.update_layout(
        title=title,
        xaxis_title="Lap",
        yaxis_title="Gap to leader (s)",
        hovermode="x unified",
        height=520,
    )
    return fig
