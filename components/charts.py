"""Plotly scientific charts styled for a minimal light engineering UI."""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


LIGHT_LAYOUT = dict(
    paper_bgcolor="rgba(255, 255, 255, 0.0)",
    plot_bgcolor="#f7f9f8",
    font=dict(family="Cabinet Grotesk, Helvetica Neue, Arial, sans-serif", color="#0d1e29", size=13),
    margin=dict(l=48, r=24, t=46, b=44),
    xaxis=dict(gridcolor="#e1e6e3", zerolinecolor="#b8c4be"),
    yaxis=dict(gridcolor="#e1e6e3", zerolinecolor="#b8c4be"),
)


def plot_hourly_weather_profile(hourly_series: List[Dict[str, Any]]) -> go.Figure:
    """24-hour temperature, dew point, and relative humidity profile from Open-Meteo."""
    df = pd.DataFrame(hourly_series)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["time"], y=df["ambient_temp_c"], name="Ambient Temp (°C)",
        mode="lines", line=dict(color="#ea580c", width=2.4),
    ))
    fig.add_trace(go.Scatter(
        x=df["time"], y=df["dew_point_c"], name="Dew Point (°C)",
        mode="lines", line=dict(color="#0d9488", width=2.2, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=df["time"], y=df["relative_humidity_pct"], name="Relative Humidity (%)",
        mode="lines", line=dict(color="#0284c7", width=2.2), yaxis="y2",
    ))
    fig.update_layout(
        **LIGHT_LAYOUT,
        title="24-Hour Atmospheric Profile",
        yaxis_title="Temperature (°C)",
        yaxis2=dict(
            title="Relative Humidity (%)",
            overlaying="y",
            side="right",
            range=[0, 100],
            gridcolor="rgba(0,0,0,0)",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        height=320,
    )
    return fig


def plot_two_sided_comparison_bar(
    scenarios: List[Dict[str, Any]],
    y_axis_title: str = "Water Output (Litres)",
) -> go.Figure:
    """
    Two-sided vertical bar graph comparing Thermodynamic Model (LEFT, Orange)
    vs Machine Learning Model (RIGHT, Blue).
    """
    labels = [s["condition"] for s in scenarios]
    thermo_vals = [s["thermo_val"] for s in scenarios]
    ml_vals = [s["ml_val"] for s in scenarios]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Thermodynamic Model",
        x=labels,
        y=thermo_vals,
        offsetgroup="thermo",
        marker=dict(color="#b84a14", line=dict(color="#8f380e", width=1)),
        text=[f"{v:.3f} L" if v is not None else "N/A" for v in thermo_vals],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Thermodynamic: %{y:.4f} L<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="LSTM Model",
        x=labels,
        y=ml_vals,
        offsetgroup="ml",
        marker=dict(color="#005288", line=dict(color="#003e68", width=1)),
        text=[f"{v:.3f} L" if v is not None else "N/A" for v in ml_vals],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>LSTM Prediction: %{y:.4f} L<extra></extra>",
    ))

    fig.update_layout(
        **LIGHT_LAYOUT,
        barmode="group",
        bargap=0.3,
        bargroupgap=0.14,
        title=dict(text="Thermodynamic Model vs. LSTM Model", y=0.96, x=0.0, xanchor="left"),
        xaxis_title="Evaluated Condition",
        yaxis_title=y_axis_title,
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0.0),
        height=400,
    )
    fig.update_layout(margin=dict(l=52, r=28, t=56, b=76))
    return fig


def plot_sensitivity_sweep(
    sweep_df: pd.DataFrame,
    x_col: str,
    x_label: str,
    title: str,
    active_x: Optional[float] = None,
    dew_point_c: Optional[float] = None,
) -> go.Figure:
    """Plot Thermodynamic vs. ML sensitivity sweep with 90% conformal band and ceiling."""
    fig = go.Figure()
    if sweep_df.empty or x_col not in sweep_df.columns:
        fig.update_layout(**LIGHT_LAYOUT, title=title, height=360)
        return fig

    x_vals = sweep_df[x_col]

    # 1. 90% Conformal uncertainty band
    if (
        "conformal_low_l_h" in sweep_df.columns
        and "conformal_high_l_h" in sweep_df.columns
        and sweep_df["conformal_high_l_h"].notna().any()
    ):
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=sweep_df["conformal_high_l_h"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=sweep_df["conformal_low_l_h"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(0, 82, 136, 0.12)",
            name="LSTM 90% Conformal Band",
            hoverinfo="skip",
        ))

    # 2. Psychrometric saturation ceiling
    if "psychro_cap_l_h" in sweep_df.columns and sweep_df["psychro_cap_l_h"].notna().any():
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=sweep_df["psychro_cap_l_h"],
            name="Psychrometric Cap",
            mode="lines",
            line=dict(color="#445866", width=1.6, dash="dot"),
            hovertemplate=f"{x_label}: %{{x}}<br>Cap: %{{y:.3f}} L/h<extra></extra>",
        ))

    # 3. Thermodynamic engine curve
    if "thermo_rate_l_h" in sweep_df.columns and sweep_df["thermo_rate_l_h"].notna().any():
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=sweep_df["thermo_rate_l_h"],
            name="Thermodynamic Engine",
            mode="lines+markers",
            line=dict(color="#b84a14", width=2.6),
            marker=dict(size=4.5, color="#b84a14"),
            hovertemplate=f"{x_label}: %{{x}}<br>Thermo: %{{y:.3f}} L/h<extra></extra>",
        ))

    # 4. LSTM model curve
    if "ml_rate_l_h" in sweep_df.columns and sweep_df["ml_rate_l_h"].notna().any():
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=sweep_df["ml_rate_l_h"],
            name="LSTM Model",
            mode="lines+markers",
            line=dict(color="#005288", width=2.8),
            marker=dict(size=4.5, color="#005288"),
            hovertemplate=f"{x_label}: %{{x}}<br>LSTM: %{{y:.3f}} L/h<extra></extra>",
        ))

    if dew_point_c is not None and x_col == "Tevp":
        fig.add_vline(
            x=float(dew_point_c),
            line_dash="dot",
            line_color="#006d77",
            line_width=1.8,
            annotation_text=f"Td {float(dew_point_c):.1f}°C",
            annotation_position="top right",
        )

    if active_x is not None:
        fig.add_vline(
            x=float(active_x),
            line_dash="dash",
            line_color="#0d1e29",
            line_width=1.8,
            annotation_text=f"Active {float(active_x):.1f}",
            annotation_position="top left",
        )

    fig.update_layout(
        **LIGHT_LAYOUT,
        title=dict(text=title, y=0.96, x=0.0, xanchor="left"),
        xaxis_title=x_label,
        yaxis_title="Water Rate (L/h)",
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0.0),
        height=370,
    )
    fig.update_layout(margin=dict(l=52, r=24, t=56, b=76))
    return fig


def plot_shap_feature_importance(importance_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of global mean |TimeSHAP| feature importance."""
    df = importance_df.sort_values("mean_abs_shap", ascending=True)
    fig = go.Figure(go.Bar(
        x=df["mean_abs_shap"],
        y=df["label"],
        orientation="h",
        marker=dict(color="#0284c7"),
        hovertemplate="<b>%{y}</b><br>Mean |TimeSHAP|: %{x:.4f} L/h<extra></extra>",
    ))
    fig.update_layout(
        **LIGHT_LAYOUT,
        title="TimeSHAP Feature Importance",
        xaxis_title="Mean |TimeSHAP| Impact (L/h)",
        yaxis_title="",
        height=370,
    )
    fig.update_layout(margin=dict(l=16, r=42, t=48, b=48))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def plot_shap_local_waterfall(importance_df: pd.DataFrame) -> go.Figure:
    """Local TimeSHAP feature contribution bar chart."""
    df = importance_df.reindex(importance_df["local_shap"].abs().sort_values(ascending=True).index)
    colors = ["#0d9488" if v >= 0 else "#dc2626" for v in df["local_shap"]]
    fig = go.Figure(go.Bar(
        x=df["local_shap"],
        y=df["label"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.4f} L/h" for v in df["local_shap"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>TimeSHAP Contribution: %{x:+.4f} L/h<extra></extra>",
    ))
    fig.update_layout(
        **LIGHT_LAYOUT,
        title="Local TimeSHAP Feature Contribution",
        xaxis_title="TimeSHAP Contribution (L/h)",
        yaxis_title="",
        height=370,
    )
    fig.update_layout(margin=dict(l=16, r=64, t=48, b=48))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    fig.update_traces(cliponaxis=False)
    return fig


def plot_timeshap_event_importance(event_df: pd.DataFrame) -> go.Figure:
    """Bar chart of TimeSHAP temporal (event-level) attributions across timesteps."""
    if event_df is None or event_df.empty:
        fig = go.Figure()
        fig.update_layout(**LIGHT_LAYOUT, title="TimeSHAP Temporal Attribution", height=350)
        return fig

    df = event_df.copy()
    colors = ["#0d9488" if v >= 0 else "#dc2626" for v in df["shap_value"]]
    fig = go.Figure(go.Bar(
        x=df["step_label"],
        y=df["shap_value"],
        marker_color=colors,
        text=[f"{v:+.4f}" for v in df["shap_value"]],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Temporal TimeSHAP: %{y:+.4f} L/h<extra></extra>",
    ))
    fig.add_hline(y=0.0, line_dash="dot", line_color="#94a3b8", line_width=1.2)
    fig.update_layout(
        **LIGHT_LAYOUT,
        title="TimeSHAP Temporal Attribution (Per Time Step)",
        xaxis_title="Sequence Time Step",
        yaxis_title="TimeSHAP Impact (L/h)",
        height=350,
    )
    fig.update_traces(cliponaxis=False)
    return fig


def plot_timeshap_cell_heatmap(
    cell_df: pd.DataFrame,
    label_map: Dict[str, str],
) -> go.Figure:
    """Heatmap of TimeSHAP cell-level (Feature x Time-Step) attributions."""
    if cell_df is None or cell_df.empty:
        fig = go.Figure()
        fig.update_layout(**LIGHT_LAYOUT, title="TimeSHAP Feature × Time-Step Heatmap", height=350)
        return fig

    pivot = cell_df.pivot_table(
        index="label",
        columns="step_label",
        values="shap_value",
        aggfunc="sum",
        fill_value=0.0,
    )
    max_abs = max(float(np.max(np.abs(pivot.to_numpy(dtype=float)))), 1e-6)
    fig = go.Figure(go.Heatmap(
        z=pivot.to_numpy(dtype=float),
        x=list(pivot.columns),
        y=list(pivot.index),
        zmid=0.0,
        zmin=-max_abs,
        zmax=max_abs,
        colorscale=[[0.0, "#dc2626"], [0.5, "#f7f9f8"], [1.0, "#0d9488"]],
        colorbar=dict(title="L/h", thickness=12),
        hovertemplate="<b>%{y}</b><br>Step: %{x}<br>TimeSHAP: %{z:+.4f} L/h<extra></extra>",
    ))
    fig.update_layout(
        **LIGHT_LAYOUT,
        title="TimeSHAP Cell-Level Attribution (Feature × Time-Step)",
        xaxis_title="Sequence Time Step",
        yaxis_title="",
        height=350,
    )
    fig.update_layout(margin=dict(l=16, r=24, t=48, b=48))
    fig.update_yaxes(automargin=True)
    return fig


def plot_shap_summary_beeswarm(
    shap_matrix: np.ndarray,
    feature_df: pd.DataFrame,
    label_map: Dict[str, str],
) -> go.Figure:
    """Plotly beeswarm-style SHAP summary plot across background samples."""
    rng = np.random.default_rng(42)
    fig = go.Figure()

    ordered_cols = sorted(
        range(len(feature_df.columns)),
        key=lambda idx: float(np.mean(np.abs(shap_matrix[:, idx]))),
    )

    y_tickvals: List[float] = []
    y_ticktext: List[str] = []

    for pos, col_idx in enumerate(ordered_cols):
        col = feature_df.columns[col_idx]
        vals = feature_df[col].astype(float).to_numpy()
        vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
        norm = (vals - vmin) / (vmax - vmin) if vmax > vmin else np.full_like(vals, 0.5)
        shaps = shap_matrix[:, col_idx]
        lbl = label_map.get(col, col)
        jitter = rng.uniform(-0.22, 0.22, size=len(shaps))

        y_tickvals.append(float(pos))
        y_ticktext.append(lbl)

        fig.add_trace(
            go.Scatter(
                x=shaps,
                y=pos + jitter,
                mode="markers",
                showlegend=False,
                customdata=np.column_stack([vals, norm]),
                marker=dict(
                    size=6.5,
                    opacity=0.82,
                    color=norm,
                    colorscale=[[0.0, "#0284c7"], [0.5, "#6366f1"], [1.0, "#dc2626"]],
                    cmin=0.0,
                    cmax=1.0,
                    showscale=(pos == len(ordered_cols) - 1),
                    colorbar=dict(title="Feature Value (Norm)", thickness=12) if pos == len(ordered_cols) - 1 else None,
                ),
                hovertemplate=(
                    f"<b>{lbl}</b><br>"
                    "SHAP Value: %{x:+.4f} L/h<br>"
                    "Raw Value: %{customdata[0]:.3f}<extra></extra>"
                ),
            )
        )

    fig.add_vline(x=0.0, line_dash="dot", line_color="#94a3b8", line_width=1.2)
    fig.update_layout(
        paper_bgcolor="rgba(255, 255, 255, 0.0)",
        plot_bgcolor="#f7f9f8",
        font=dict(family="Cabinet Grotesk, Helvetica Neue, Arial, sans-serif", color="#0d1e29", size=13),
        margin=dict(l=48, r=24, t=46, b=44),
        title="Global TimeSHAP Summary Plot",
        xaxis=dict(title="TimeSHAP Value (L/h)", gridcolor="#e1e6e3", zerolinecolor="#b8c4be"),
        yaxis=dict(
            title="",
            tickmode="array",
            tickvals=y_tickvals,
            ticktext=y_ticktext,
            gridcolor="#ecefed",
        ),
        height=420,
    )
    return fig


def plot_dataset_timeseries(df: pd.DataFrame, max_points: int = 3000) -> go.Figure:
    """Historical AWG water output across dataset record sequence."""
    valid = df.dropna(subset=["water_output"])
    if len(valid) > max_points:
        step = max(1, len(valid) // max_points)
        valid = valid.iloc[::step]

    fig = go.Figure(go.Scattergl(
        x=valid["record_index"],
        y=valid["water_output"],
        mode="lines",
        line=dict(color="#0d9488", width=1.2),
        name="Water Output (L)",
    ))
    fig.update_layout(
        **LIGHT_LAYOUT,
        title="Historical Water Output Over Time",
        xaxis_title="Record Index",
        yaxis_title="Water Output (L)",
        height=320,
    )
    return fig


def plot_dataset_scatter(
    df: pd.DataFrame,
    x_col: str,
    x_label: str,
    color: str = "#0284c7",
    max_points: int = 4000,
) -> go.Figure:
    """Scatter relationship between an environmental driver and historical water output."""
    valid = df.dropna(subset=[x_col, "water_output"])
    if len(valid) > max_points:
        valid = valid.sample(n=max_points, random_state=42)

    fig = go.Figure(go.Scattergl(
        x=valid[x_col],
        y=valid["water_output"],
        mode="markers",
        marker=dict(color=color, size=4.5, opacity=0.55),
    ))
    fig.update_layout(
        **LIGHT_LAYOUT,
        title=f"Water Output vs. {x_label}",
        xaxis_title=x_label,
        yaxis_title="Water Output (L)",
        height=300,
    )
    return fig


def plot_machine_param_distributions(df: pd.DataFrame) -> go.Figure:
    """Box distribution of historical machine temperatures in AWG_Dataset_clean.csv."""
    fig = go.Figure()
    specs = [
        ("Tevp", "Tevp (°C)", "#0284c7"),
        ("Thot", "Thot (°C)", "#ea580c"),
        ("Tcold", "Tcold (°C)", "#0d9488"),
        ("Th_TEC", "Th,TEC (°C)", "#dc2626"),
    ]
    for col, label, col_hex in specs:
        if col in df.columns and df[col].notna().any():
            fig.add_trace(go.Box(
                y=df[col].dropna(),
                name=label,
                marker_color=col_hex,
                boxmean="sd",
            ))

    fig.update_layout(
        **LIGHT_LAYOUT,
        title="Machine Parameter Distributions",
        yaxis_title="Temperature (°C)",
        height=330,
    )
    return fig


def plot_production_trajectory(
    trajectory_df: pd.DataFrame,
    target_litres: float,
    estimated_hours: Optional[float],
    location_name: str,
) -> go.Figure:
    """Dual-axis time-step cumulative water accumulation & hourly production rate."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=trajectory_df["hour_index"],
            y=trajectory_df["hourly_rate_l_h"],
            name="Hourly Model Rate (L/h)",
            marker=dict(color="rgba(2, 132, 199, 0.28)", line=dict(color="#0284c7", width=1)),
            hovertemplate="Hour %{x}<br>Rate: %{y:.3f} L/h<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.add_trace(
        go.Scatter(
            x=trajectory_df["hour_index"],
            y=trajectory_df["cumulative_litres"],
            name="Cumulative Water (L)",
            mode="lines+markers",
            line=dict(color="#0d9488", width=3.0),
            marker=dict(size=5, color="#0d9488"),
            fill="tozeroy",
            fillcolor="rgba(13, 148, 136, 0.10)",
            hovertemplate="Hour %{x}<br>Accumulated: %{y:.3f} L<extra></extra>",
        ),
        secondary_y=False,
    )

    if target_litres > 0:
        fig.add_hline(
            y=target_litres,
            line_dash="dash",
            line_color="#dc2626",
            line_width=1.8,
            annotation_text=f"Target: {target_litres:.1f} L",
            annotation_position="top left",
            secondary_y=False,
        )

    if estimated_hours is not None and estimated_hours <= float(trajectory_df["hour_index"].max()):
        fig.add_vline(
            x=estimated_hours,
            line_dash="dot",
            line_color="#16a34a",
            line_width=2.0,
            annotation_text=f"Target reached ~{estimated_hours:.1f}h",
            annotation_position="top right",
        )

    fig.update_layout(
        paper_bgcolor="rgba(255, 255, 255, 0.0)",
        plot_bgcolor="#f7f9f8",
        font=dict(family="Cabinet Grotesk, Helvetica Neue, Arial, sans-serif", color="#0d1e29", size=13),
        margin=dict(l=52, r=52, t=64, b=68),
        title=dict(text=f"Time-Step Water Accumulation Forecast — {location_name}", y=0.96, x=0.0, xanchor="left"),
        xaxis=dict(title="Operating Hours Elapsed", gridcolor="#e1e6e3", dtick=2),
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0.0),
        height=380,
    )
    fig.update_yaxes(title_text="Cumulative Water (L)", gridcolor="#e1e6e3", secondary_y=False)
    fig.update_yaxes(title_text="Hourly Rate (L/h)", gridcolor="rgba(0,0,0,0)", secondary_y=True)
    return fig


def plot_top5_rate_and_time(top5_results: List[Any], target_litres: float) -> go.Figure:
    """Compare Expected Production Rate (L/h) and Estimated Time (h) across Top 5 locations."""
    cities = [r.location.name for r in top5_results]
    rates = [float(r.estimated_hourly_rate_l_h or 0.0) for r in top5_results]
    times = [
        float(r.time_estimate.estimated_hours)
        if (r.time_estimate and r.time_estimate.estimated_hours is not None)
        else 0.0
        for r in top5_results
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Expected Production Rate (L/h)",
            f"Estimated Time for {target_litres:.1f} L (Hours)",
        ),
        horizontal_spacing=0.14,
    )

    fig.add_trace(
        go.Bar(
            x=cities,
            y=rates,
            marker_color="#0284c7",
            text=[f"{v:.3f}" for v in rates],
            textposition="outside",
            name="Rate (L/h)",
            hovertemplate="<b>%{x}</b><br>Avg Rate: %{y:.3f} L/h<extra></extra>",
        ),
        row=1,
        col=1,
    )

    time_colors = [
        "#16a34a" if r.can_achieve_target else ("#eab308" if r.suitability_tier == "MODERATELY_SUITABLE" else "#dc2626")
        for r in top5_results
    ]
    fig.add_trace(
        go.Bar(
            x=cities,
            y=times,
            marker_color=time_colors,
            text=[f"{v:.1f}h" if v > 0 else "N/A" for v in times],
            textposition="outside",
            name="Est. Hours",
            hovertemplate="<b>%{x}</b><br>Est. Time: %{y:.2f} h<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        paper_bgcolor="rgba(255, 255, 255, 0.0)",
        plot_bgcolor="#f7f9f8",
        font=dict(family="Cabinet Grotesk, Helvetica Neue, Arial, sans-serif", color="#0d1e29", size=13),
        margin=dict(l=46, r=24, t=54, b=42),
        showlegend=False,
        height=340,
    )
    fig.update_yaxes(gridcolor="#e1e6e3")
    return fig


def plot_top5_environmental_radar(top5_results: List[Any]) -> go.Figure:
    """Radar comparison of normalized environmental suitability drivers across Top 5 cities."""
    fig = go.Figure()
    axes_spec = [
        ("relative_humidity_pct", "RH (%)", 0.0, 100.0),
        ("dew_point_c", "Dew Pt (°C)", 0.0, 32.0),
        ("ambient_temp_c", "Temp (°C)", 5.0, 48.0),
        ("wind_speed_ms", "Wind (m/s)", 0.0, 10.0),
        ("solar_radiation_wm2", "Solar (W/m²)", 0.0, 1100.0),
    ]
    palette = ["#005288", "#006d77", "#1b6e44", "#b84a14", "#0d2233"]
    theta_labels = [lbl for _, lbl, _, _ in axes_spec] + [axes_spec[0][1]]

    for idx, res in enumerate(top5_results):
        w = res.weather_data or {}
        norm_vals: List[float] = []
        raw_vals: List[str] = []
        for key, _, lo, hi in axes_spec:
            v = float(w.get(key) or 0.0)
            norm = max(0.0, min(100.0, ((v - lo) / max(hi - lo, 1e-6)) * 100.0))
            norm_vals.append(round(norm, 1))
            raw_vals.append(f"{v:.1f}")
        norm_vals.append(norm_vals[0])
        raw_vals.append(raw_vals[0])

        fig.add_trace(
            go.Scatterpolar(
                r=norm_vals,
                theta=theta_labels,
                fill="toself",
                opacity=0.28 if idx > 0 else 0.42,
                line=dict(color=palette[idx % len(palette)], width=2.2),
                name=f"#{res.rank} {res.location.name}",
                text=raw_vals,
                hovertemplate="<b>%{fullData.name}</b><br>%{theta}: %{text} (%{r:.0f}% scale)<extra></extra>",
            )
        )

    fig.update_layout(
        paper_bgcolor="rgba(255, 255, 255, 0.0)",
        font=dict(family="Cabinet Grotesk, Helvetica Neue, Arial, sans-serif", color="#0d1e29", size=12),
        margin=dict(l=48, r=48, t=54, b=40),
        title="Environmental Profile Comparison (Top 5)",
        polar=dict(
            bgcolor="#ecefed",
            radialaxis=dict(visible=True, range=[0, 100], ticksuffix="%", gridcolor="#d4dbd7"),
            angularaxis=dict(gridcolor="#d4dbd7"),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, x=0.0),
        height=390,
    )
    return fig


def plot_top5_machine_settings(top5_results: List[Any]) -> go.Figure:
    """Grouped bar chart comparing required machine setpoints across Top 5 locations."""
    cities = [f"#{r.rank} {r.location.name}" for r in top5_results]
    param_specs = [
        ("Tevp", "Tevp (°C)", "#0284c7"),
        ("Tcold", "Tcold (°C)", "#0d9488"),
        ("Th_TEC", "Th,TEC (°C)", "#dc2626"),
        ("Thot", "Thot (°C)", "#ea580c"),
    ]
    fig = go.Figure()
    for key, label, color in param_specs:
        vals = [
            float(r.best_config.params[key])
            if (r.best_config and r.best_config.params and key in r.best_config.params)
            else 0.0
            for r in top5_results
        ]
        fig.add_trace(
            go.Bar(
                name=label,
                x=cities,
                y=vals,
                marker_color=color,
                text=[f"{v:.1f}" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y:.1f}} °C<extra></extra>",
            )
        )

    fig.update_layout(
        **LIGHT_LAYOUT,
        barmode="group",
        title="Recommended Machine Setpoints Across Top 5 Locations",
        yaxis_title="Temperature (°C)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
        height=360,
    )
    return fig


def plot_lstm_water_production(lstm_result: Any) -> go.Figure:
    """Plot historical water production vs. LSTM predicted trajectory with forecast boundary."""
    fig = go.Figure()
    hist_df = getattr(lstm_result, "historical_df", None) if lstm_result is not None else None
    pred_df = getattr(lstm_result, "predicted_df", None) if lstm_result is not None else None
    time_range = getattr(lstm_result, "time_range", "Daily") if lstm_result is not None else "Daily"
    metrics = getattr(lstm_result, "metrics", None) if lstm_result is not None else None
    unit = getattr(metrics, "target_unit", "L/h") if metrics is not None else "L/h"

    has_hist = isinstance(hist_df, pd.DataFrame) and not hist_df.empty
    has_pred = isinstance(pred_df, pd.DataFrame) and not pred_df.empty

    if has_hist:
        x_col = "timestamp" if "timestamp" in hist_df.columns else hist_df.columns[0]
        y_col = "water_output" if "water_output" in hist_df.columns else (
            "water_l_h" if "water_l_h" in hist_df.columns else hist_df.columns[-1]
        )
        fig.add_trace(
            go.Scatter(
                x=hist_df[x_col],
                y=hist_df[y_col],
                name=f"Historical ({unit})",
                mode="lines+markers",
                line=dict(color="#006d77", width=2.4),
                marker=dict(size=4.5, color="#006d77"),
                hovertemplate=f"<b>%{{x}}</b><br>Historical: %{{y:.3f}} {unit}<extra></extra>",
            )
        )

    if has_pred:
        px_col = "timestamp" if "timestamp" in pred_df.columns else pred_df.columns[0]
        py_col = "predicted_water" if "predicted_water" in pred_df.columns else (
            "water_output" if "water_output" in pred_df.columns else pred_df.columns[-1]
        )
        fig.add_trace(
            go.Scatter(
                x=pred_df[px_col],
                y=pred_df[py_col],
                name=f"LSTM Predicted ({unit})",
                mode="lines+markers",
                line=dict(color="#6d28d9", width=2.6, dash="dash"),
                marker=dict(size=5, color="#6d28d9", symbol="diamond"),
                hovertemplate=f"<b>%{{x}}</b><br>LSTM Forecast: %{{y:.3f}} {unit}<extra></extra>",
            )
        )

    forecast_ts = getattr(lstm_result, "forecast_start_timestamp", None) if lstm_result is not None else None
    if forecast_ts is not None and (has_hist or has_pred):
        fig.add_shape(
            type="line",
            x0=forecast_ts,
            x1=forecast_ts,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(color="#445866", width=1.6, dash="dot"),
        )
        fig.add_annotation(
            x=forecast_ts,
            y=1,
            yref="paper",
            text="Forecast Start",
            showarrow=False,
            yanchor="bottom",
            font=dict(size=11, color="#445866"),
        )

    if not has_hist and not has_pred:
        fig.add_annotation(
            text="LSTM forecast data unavailable — awaiting backend connection",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color="#445866"),
        )

    fig.update_layout(
        **LIGHT_LAYOUT,
        title=dict(text=f"LSTM Water Production Forecast ({time_range})", y=0.96, x=0.0, xanchor="left"),
        xaxis_title="Timestamp",
        yaxis_title=f"Water Production ({unit})",
        legend=dict(orientation="h", yanchor="top", y=-0.20, x=0.0),
        height=370,
    )
    fig.update_layout(margin=dict(l=52, r=24, t=56, b=72))
    return fig


def plot_temporal_environment(df: Optional[pd.DataFrame], time_range: str = "Daily") -> go.Figure:
    """Plot temporal ambient temperature (y1) and relative humidity (y2) trends."""
    fig = go.Figure()
    if df is None or df.empty:
        fig.add_annotation(
            text="No temporal environmental telemetry available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color="#445866"),
        )
        fig.update_layout(**LIGHT_LAYOUT, title=f"Environmental Trends ({time_range})", height=340)
        return fig

    x_vals = df["timestamp"] if "timestamp" in df.columns else df.index
    if "ambient_temp" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df["ambient_temp"],
                name="Ambient Temp (°C)",
                mode="lines+markers",
                line=dict(color="#b84a14", width=2.4),
                marker=dict(size=4, color="#b84a14"),
                hovertemplate="<b>%{x}</b><br>Ambient Temp: %{y:.2f} °C<extra></extra>",
            )
        )
    if "relative_humidity" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df["relative_humidity"],
                name="Relative Humidity (%)",
                mode="lines+markers",
                line=dict(color="#005288", width=2.4),
                marker=dict(size=4, color="#005288"),
                yaxis="y2",
                hovertemplate="<b>%{x}</b><br>Relative Humidity: %{y:.1f} %<extra></extra>",
            )
        )

    fig.update_layout(
        **LIGHT_LAYOUT,
        title=dict(text=f"Temporal Environmental Conditions ({time_range})", y=0.96, x=0.0, xanchor="left"),
        xaxis_title="Timestamp",
        yaxis_title="Ambient Temperature (°C)",
        yaxis2=dict(
            title="Relative Humidity (%)",
            overlaying="y",
            side="right",
            range=[0, 100],
            gridcolor="rgba(0,0,0,0)",
        ),
        legend=dict(orientation="h", yanchor="top", y=-0.20, x=0.0),
        height=350,
    )
    fig.update_layout(margin=dict(l=52, r=52, t=56, b=72))
    return fig


def plot_temporal_machine_params(df: Optional[pd.DataFrame], time_range: str = "Daily") -> go.Figure:
    """Plot temporal AWG machine thermal setpoints (Tevp, Thot, Tcold, Th_TEC)."""
    fig = go.Figure()
    if df is None or df.empty:
        fig.add_annotation(
            text="No temporal machine telemetry available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color="#445866"),
        )
        fig.update_layout(**LIGHT_LAYOUT, title=f"Machine Thermal Setpoints ({time_range})", height=340)
        return fig

    x_vals = df["timestamp"] if "timestamp" in df.columns else df.index
    specs = [
        ("Tevp", "Tevp (°C)", "#005288"),
        ("Thot", "Thot (°C)", "#b84a14"),
        ("Tcold", "Tcold (°C)", "#006d77"),
        ("Th_TEC", "Th,TEC (°C)", "#a81e22"),
    ]
    for col, label, color in specs:
        if col in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=df[col],
                    name=label,
                    mode="lines+markers",
                    line=dict(color=color, width=2.2),
                    marker=dict(size=4, color=color),
                    hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y:.2f}} °C<extra></extra>",
                )
            )

    fig.update_layout(
        **LIGHT_LAYOUT,
        title=dict(text=f"Temporal Machine Parameters ({time_range})", y=0.96, x=0.0, xanchor="left"),
        xaxis_title="Timestamp",
        yaxis_title="Temperature (°C)",
        legend=dict(orientation="h", yanchor="top", y=-0.20, x=0.0),
        height=350,
    )
    fig.update_layout(margin=dict(l=52, r=24, t=56, b=72))
    return fig


def plot_shap_impact_ranking(local_df: Optional[pd.DataFrame]) -> go.Figure:
    """Horizontal bar chart of SHAP feature impacts sorted by absolute contribution."""
    fig = go.Figure()
    if local_df is None or local_df.empty:
        fig.add_annotation(
            text="SHAP explanations unavailable",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color="#445866"),
        )
        fig.update_layout(**LIGHT_LAYOUT, title="SHAP Feature Impact Ranking", height=340)
        return fig

    label_col = "label" if "label" in local_df.columns else (
        "feature" if "feature" in local_df.columns else local_df.columns[0]
    )
    val_col = "local_shap" if "local_shap" in local_df.columns else (
        "shap_value" if "shap_value" in local_df.columns else local_df.columns[-1]
    )

    df_sorted = local_df.copy()
    df_sorted["_abs"] = df_sorted[val_col].astype(float).abs()
    df_sorted = df_sorted.sort_values("_abs", ascending=True)
    vals = df_sorted[val_col].astype(float)
    colors = ["#006d77" if v >= 0 else "#a81e22" for v in vals]

    fig.add_trace(
        go.Bar(
            x=vals,
            y=df_sorted[label_col],
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:+.4f}" for v in vals],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>SHAP Impact: %{x:+.4f} L/h<extra></extra>",
        )
    )
    fig.update_layout(
        **LIGHT_LAYOUT,
        title=dict(text="SHAP Feature Impact Ranking", y=0.96, x=0.0, xanchor="left"),
        xaxis_title="SHAP Contribution (L/h)",
        yaxis_title="",
        height=360,
    )
    fig.update_layout(margin=dict(l=16, r=64, t=54, b=48))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    fig.update_traces(cliponaxis=False)
    return fig
