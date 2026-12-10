"""
AvionVision - Visualizations Module
Reusable Plotly charts styled with dark charcoal background and forest green accents
for biodiversity analytics and species prediction confidence scores.
"""

import plotly.graph_objects as go
import pandas as pd

# Professional Dark Dashboard Color Palette
BG_DARK = "#101418"
PANEL_DARK = "#191F25"
ACCENT_GREEN = "#35B779"
ACCENT_GREEN_MUTED = "#288B5C"
ACCENT_GREEN_LIGHT = "#4CD391"
TEXT_WHITE = "#FFFFFF"
TEXT_MUTED = "#9EABB8"
GRID_COLOR = "#26303A"

FONT_FAMILY = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

def _apply_dark_theme(fig, title: str = "", height: int = 380):
    """Apply consistent premium dark styling to a Plotly figure."""
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(family=FONT_FAMILY, size=15, color=TEXT_WHITE),
            x=0.02,
            y=0.95
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, color=TEXT_MUTED, size=12),
        margin=dict(l=40, r=30, t=50 if title else 20, b=40),
        height=height,
        hoverlabel=dict(
            bgcolor=PANEL_DARK,
            font_size=12,
            font_family=FONT_FAMILY,
            font_color=TEXT_WHITE,
            bordercolor=GRID_COLOR
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor=GRID_COLOR,
            gridwidth=1,
            zeroline=False,
            color=TEXT_MUTED,
            tickfont=dict(color=TEXT_MUTED, size=11)
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=GRID_COLOR,
            gridwidth=1,
            zeroline=False,
            color=TEXT_MUTED,
            tickfont=dict(color=TEXT_MUTED, size=11)
        )
    )
    return fig

def plot_top5_confidence(top5_df: pd.DataFrame) -> go.Figure:
    """
    Render horizontal bar chart for the top 5 predicted bird species and their confidence scores.
    top5_df has columns: ['species', 'confidence'] where confidence is in % (0 - 100).
    """
    df_sorted = top5_df.sort_values(by="confidence", ascending=True).reset_index(drop=True)
    
    # Highlight the #1 prediction with brighter accent green
    colors = [ACCENT_GREEN_MUTED] * (len(df_sorted) - 1) + [ACCENT_GREEN]
    
    fig = go.Figure(
        go.Bar(
            x=df_sorted["confidence"],
            y=df_sorted["species"],
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(color="rgba(255,255,255,0.08)", width=1),
                cornerradius=4
            ),
            text=[f"  <b>{val:.1f}%</b>" for val in df_sorted["confidence"]],
            textposition="outside",
            textfont=dict(color=TEXT_WHITE, size=12, family=FONT_FAMILY),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Confidence: %{x:.2f}%<extra></extra>"
        )
    )
    
    max_val = max(df_sorted["confidence"].max() * 1.18, 10.0)
    fig = _apply_dark_theme(fig, title="Top 5 Species Prediction Probabilities", height=320)
    fig.update_layout(
        margin=dict(l=40, r=65, t=50, b=40),
        xaxis=dict(
            range=[0, min(105, max_val)],
            title=dict(text="Confidence Score (%)", font=dict(color=TEXT_MUTED, size=12)),
            ticksuffix="%"
        ),
        yaxis=dict(
            title="",
            autorange=True
        )
    )
    return fig

def plot_species_distribution(df: pd.DataFrame) -> go.Figure:
    """Render vertical bar chart of observation counts per bird species."""
    if df.empty:
        return _empty_chart("No observation data available yet.")
        
    counts = df["species"].value_counts().reset_index()
    counts.columns = ["species", "count"]
    
    fig = go.Figure(
        go.Bar(
            x=counts["species"],
            y=counts["count"],
            marker=dict(
                color=ACCENT_GREEN,
                line=dict(color="rgba(255,255,255,0.05)", width=1),
                cornerradius=4
            ),
            text=counts["count"],
            textposition="outside",
            textfont=dict(color=TEXT_WHITE, size=11, family=FONT_FAMILY),
            hovertemplate="<b>%{x}</b><br>Count: %{y}<extra></extra>"
        )
    )
    
    fig.update_layout(
        xaxis=dict(
            title="",
            tickangle=-40,
            tickfont=dict(size=10, color=TEXT_MUTED)
        ),
        yaxis=dict(
            title=dict(text="Observation Count", font=dict(color=TEXT_MUTED, size=12)),
            dtick=max(1, int(counts["count"].max() / 5)) if not counts.empty else 1
        )
    )
    
    return _apply_dark_theme(fig, title="Species Frequency Distribution", height=420)

def plot_observation_trends(df: pd.DataFrame) -> go.Figure:
    """Render daily observation trends over time as a smooth line with filled gradient."""
    if df.empty:
        return _empty_chart("No observation trends available.")
        
    daily_df = df.copy()
    daily_df["date"] = pd.to_datetime(daily_df["timestamp"]).dt.date
    trend = daily_df.groupby("date").size().reset_index(name="count")
    trend = trend.sort_values("date")
    
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trend["date"],
            y=trend["count"],
            mode="lines+markers",
            name="Observations",
            line=dict(color=ACCENT_GREEN, width=2.5, shape="spline", smoothing=0.8),
            marker=dict(size=6, color=ACCENT_GREEN_LIGHT, line=dict(color=BG_DARK, width=1.5)),
            fill="tozeroy",
            fillcolor="rgba(53, 183, 121, 0.12)",
            hovertemplate="<b>Date:</b> %{x}<br><b>Observations:</b> %{y}<extra></extra>"
        )
    )
    
    fig.update_layout(
        xaxis=dict(
            title="",
            showgrid=True
        ),
        yaxis=dict(
            title=dict(text="Daily Observations", font=dict(color=TEXT_MUTED, size=12)),
            zeroline=False
        )
    )
    
    return _apply_dark_theme(fig, title="Monitoring Activity Trend Over Time", height=360)

def plot_confidence_distribution(df: pd.DataFrame) -> go.Figure:
    """Render histogram showing the spread of prediction confidence percentages."""
    if df.empty:
        return _empty_chart("No confidence metrics recorded.")
        
    fig = go.Figure(
        go.Histogram(
            x=df["confidence"],
            nbinsx=15,
            marker=dict(
                color=ACCENT_GREEN,
                line=dict(color=BG_DARK, width=1.2),
                cornerradius=3
            ),
            hovertemplate="Confidence Range: %{x}%<br>Observations: %{y}<extra></extra>"
        )
    )
    
    fig.update_layout(
        xaxis=dict(
            title=dict(text="Prediction Confidence (%)", font=dict(color=TEXT_MUTED, size=12)),
            ticksuffix="%",
            range=[0, 100]
        ),
        yaxis=dict(
            title=dict(text="Observation Count", font=dict(color=TEXT_MUTED, size=12))
        )
    )
    
    return _apply_dark_theme(fig, title="Confidence Score Distribution", height=360)

def plot_species_share_donut(df: pd.DataFrame) -> go.Figure:
    """Render donut chart for the top species observed."""
    if df.empty:
        return _empty_chart("No species observed.")
        
    counts = df["species"].value_counts().reset_index()
    counts.columns = ["species", "count"]
    
    # Group beyond top 6 into 'Other'
    if len(counts) > 6:
        top_counts = counts.iloc[:6].copy()
        other_sum = counts.iloc[6:]["count"].sum()
        top_counts = pd.concat([
            top_counts,
            pd.DataFrame([{"species": "Other Species", "count": other_sum}])
        ], ignore_index=True)
    else:
        top_counts = counts
        
    colors = [
        "#35B779", "#2E9F68", "#248354", "#1F6C46", "#175235", "#3ECF89", "#2B3C46"
    ]
    
    fig = go.Figure(
        go.Pie(
            labels=top_counts["species"],
            values=top_counts["count"],
            hole=0.62,
            marker=dict(colors=colors, line=dict(color=BG_DARK, width=2)),
            textinfo="percent",
            textfont=dict(color=TEXT_WHITE, size=11, family=FONT_FAMILY),
            hovertemplate="<b>%{label}</b><br>Count: %{value} (%{percent})<extra></extra>"
        )
    )
    
    fig = _apply_dark_theme(fig, title="Species Proportion Breakdown", height=380)
    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.3,
            xanchor="center",
            x=0.5,
            font=dict(size=10, color=TEXT_MUTED)
        ),
        margin=dict(l=20, r=20, t=50, b=80),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False)
    )
    return fig

def _empty_chart(message: str) -> go.Figure:
    """Return a minimalist placeholder chart when dataset is empty."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color=TEXT_MUTED, family=FONT_FAMILY)
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=320,
        margin=dict(l=20, r=20, t=20, b=20)
    )
    return fig
