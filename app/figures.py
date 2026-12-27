"""the four live plots of the demo, drawn from the posterior draws (app/core.py summarize), dark mode.
interactive plotly charts: hover any line, band, dot or bar for a plain explanation of what it is."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cuspcore.constants import CLASSIFY_RADIUS_KPC, CORE_MAX_SLOPE, CUSP_MIN_SLOPE  # noqa: E402

# palette only, as in the slides: the network in sage, data and truth in white, calls core blue / cusp lavender
BG, BLUE, LAVENDER, SAGE = "#23201B", "#34369B", "#7C67A0", "#C8C693"
W_SOFT, W_MUTED, GRID = "rgba(255,255,255,0.86)", "rgba(255,255,255,0.6)", "rgba(255,255,255,0.08)"
FONT = dict(family="Space Grotesk, sans-serif", color=W_SOFT, size=12)
BAND95, BAND68 = "rgba(200,198,147,0.18)", "rgba(200,198,147,0.38)"
CORE_ZONE, CUSP_ZONE, DATA_ZONE = "rgba(52,54,155,0.35)", "rgba(124,103,160,0.25)", "rgba(255,255,255,0.05)"
HEIGHT = 430


def show(col, fig) -> None:
    col.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _layout(fig: go.Figure, title: str, x: str, y: str, logx=False, logy=False) -> go.Figure:
    axis = dict(gridcolor=GRID, zeroline=False, linecolor=W_MUTED, tickcolor=W_MUTED, ticks="outside",
                title_font=dict(size=12), showspikes=False)
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(color=SAGE, size=15)),
        paper_bgcolor=BG, plot_bgcolor=BG, font=FONT, height=HEIGHT, margin=dict(l=60, r=15, t=40, b=105),
        hovermode="closest", hoverlabel=dict(bgcolor=BG, bordercolor=W_MUTED, font=dict(family=FONT["family"], color="#FFFFFF", size=12)),
        # legend under the x label, so it never runs into the title in a narrow column
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.22, yanchor="top", bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        xaxis=dict(axis, title=x, type="log" if logx else "linear", **({"dtick": 1} if logx else {})),
        yaxis=dict(axis, title=y, type="log" if logy else "linear", **({"dtick": 1} if logy else {})))
    fig.update_layout(title_y=0.97)
    return fig


def _band(fig: go.Figure, x, lo, hi, colour: str, name: str, legend: bool = True) -> None:
    """a shaded range between lo and hi. hovering it is quiet; the median line carries the numbers."""
    fig.add_trace(go.Scatter(x=x, y=lo, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=hi, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=colour,
                             name=name, hoverinfo="skip", showlegend=legend))


def _data_zone(fig: go.Figure, s: dict) -> None:
    fig.add_vrect(x0=float(s["r_obs"].min()), x1=float(s["r_obs"].max()), fillcolor=DATA_ZONE, line_width=0, layer="below")
    fig.add_vline(x=CLASSIFY_RADIUS_KPC, line=dict(color=W_MUTED, dash="dot", width=1))
    fig.add_annotation(x=np.log10(CLASSIFY_RADIUS_KPC), y=0.98, yref="paper", text=" 0.5 kpc", showarrow=False,
                       xanchor="left", yanchor="top", font=dict(size=10, color=W_MUTED))


def rotation_curve(s: dict) -> go.Figure:
    """observed points, gas and star pulls at the posterior median m/l, and the model's predicted curve."""
    fig = go.Figure()
    r, c = s["r_obs"], s["curve"]
    _band(fig, r, c["lo95"], c["hi95"], BAND95, "model, 95%")
    _band(fig, r, c["lo68"], c["hi68"], BAND68, "model, 68%")
    fig.add_trace(go.Scatter(x=r, y=c["median"], mode="lines", line=dict(color=SAGE, width=2), name="model",
                             customdata=np.c_[c["lo68"], c["hi68"]],
                             hovertemplate="<b>model</b> at %{x:.2f} kpc<br>speed %{y:.0f} km/s<br>"
                                           "likely %{customdata[0]:.0f} to %{customdata[1]:.0f} km/s<br>"
                                           "<i>stars + gas + dark matter it found</i><extra></extra>"))
    sq = lambda v: v * np.abs(v)
    root = lambda v2: np.sign(v2) * np.sqrt(np.abs(v2))
    parts = [("gas", root(sq(s["v_gas"])), "dot", "pull of the gas alone")]
    parts.append(("stellar disk", root(s["ml_disk"] * sq(s["v_disk"])), "dash", "pull of the disk stars alone"))
    if np.any(s["v_bulge"] != 0):
        parts.append(("bulge", root(s["ml_bulge"] * sq(s["v_bulge"])), "dashdot", "pull of the bulge stars alone"))
    for name, v, dash, what in parts:
        fig.add_trace(go.Scatter(x=r, y=v, mode="lines", line=dict(color=W_MUTED, width=1.4, dash=dash), name=name,
                                 hovertemplate=f"<b>{name}</b> at %{{x:.2f}} kpc<br>%{{y:.0f}} km/s<br><i>{what}</i><extra></extra>"))
    fig.add_trace(go.Scatter(x=r, y=s["v_obs"], mode="markers", name="observed",
                             marker=dict(color="#FFFFFF", size=7),
                             error_y=dict(type="data", array=s["e_v_obs"], color="rgba(255,255,255,0.7)", thickness=1, width=0),
                             customdata=s["e_v_obs"],
                             hovertemplate="<b>measured</b> at %{x:.2f} kpc<br>%{y:.0f} ± %{customdata:.0f} km/s<br>"
                                           "<i>the bar shows the measurement error</i><extra></extra>"))
    top = float(np.max(np.r_[c["hi95"], s["v_obs"] + s["e_v_obs"]]))
    _layout(fig, "rotation curve", "radius (kpc)", "rotation speed (km/s)")
    fig.update_xaxes(range=[0, float(r.max()) * 1.05])
    fig.update_yaxes(range=[min(0.0, float(np.min(parts[0][1])) * 1.1), top * 1.1])
    return fig


def density_profile(s: dict) -> go.Figure:
    """dark matter density rho(r) with 68 / 95% bands, and the truth for a simulated galaxy."""
    fig = go.Figure()
    d, r = s["density"], s["r_grid"]
    _data_zone(fig, s)
    _band(fig, r, d["lo95"], d["hi95"], BAND95, "95% range")
    _band(fig, r, d["lo68"], d["hi68"], BAND68, "68% range")
    fig.add_trace(go.Scatter(x=r, y=d["median"], mode="lines", line=dict(color=SAGE, width=2.2), name="model",
                             hovertemplate="<b>model</b> at %{x:.2f} kpc<br>%{y:.2e} Msun per kpc³<br>"
                                           "<i>how much dark matter is packed here</i><extra></extra>"))
    if "truth" in s:
        fig.add_trace(go.Scatter(x=r, y=s["truth"]["density"], mode="lines", line=dict(color="#FFFFFF", width=1.6, dash="dash"),
                                 name="true", hovertemplate="<b>true halo</b> at %{x:.2f} kpc<br>%{y:.2e} Msun per kpc³<extra></extra>"))
    _layout(fig, "dark matter density", "radius (kpc)", "density (Msun / kpc³)", logx=True, logy=True)
    fig.update_yaxes(exponentformat="power")
    return fig


def slope_profile(s: dict) -> go.Figure:
    """the log slope -dln rho / dln r against radius: flat near 0 is a core, near 1 or more a cusp."""
    fig = go.Figure()
    g, r = s["slope"], s["r_grid"]
    fig.add_hrect(y0=0, y1=CORE_MAX_SLOPE, fillcolor=CORE_ZONE, line_width=0, layer="below")
    fig.add_hrect(y0=CUSP_MIN_SLOPE, y1=3.5, fillcolor=CUSP_ZONE, line_width=0, layer="below")
    _data_zone(fig, s)
    _band(fig, r, g["lo95"], g["hi95"], BAND95, "95% range")
    _band(fig, r, g["lo68"], g["hi68"], BAND68, "68% range")
    kind = np.where(g["median"] < CORE_MAX_SLOPE, "core-like (flat)",
                    np.where(g["median"] > CUSP_MIN_SLOPE, "cusp-like (steep)", "in between"))
    fig.add_trace(go.Scatter(x=r, y=g["median"], mode="lines", line=dict(color=SAGE, width=2.2), name="model",
                             customdata=np.c_[g["lo68"], g["hi68"], kind],
                             hovertemplate="<b>model</b> at %{x:.2f} kpc<br>slope %{y:.2f} → %{customdata[2]}<br>"
                                           "likely %{customdata[0]:.2f} to %{customdata[1]:.2f}<extra></extra>"))
    if "truth" in s:
        fig.add_trace(go.Scatter(x=r, y=s["truth"]["slope"], mode="lines", line=dict(color="#FFFFFF", width=1.6, dash="dash"),
                                 name="true", hovertemplate="<b>true halo</b> at %{x:.2f} kpc<br>slope %{y:.2f}<extra></extra>"))
    for y, text in ((0.25, "core"), (1.1, "cusp")):
        fig.add_annotation(x=0, xref="paper", xanchor="left", y=y, text=text, showarrow=False, font=dict(size=11, color=W_SOFT))
    _layout(fig, "how steep is the halo?", "radius (kpc)", "slope (0 = flat)", logx=True)
    fig.update_yaxes(range=[0, 3.5])
    return fig


def slope_distribution(s: dict, fits: dict | None = None) -> go.Figure:
    """the 1000 guessed slopes at 0.5 kpc as a histogram, with the core and cusp zones and the formula fits."""
    fig = go.Figure()
    bins = np.linspace(0, 2.5, 51)
    mid, width = (bins[:-1] + bins[1:]) / 2, bins[1] - bins[0]
    zone = np.where(mid < CORE_MAX_SLOPE, "core zone", np.where(mid > CUSP_MIN_SLOPE, "cusp zone", "in between"))
    fig.add_vrect(x0=0, x1=CORE_MAX_SLOPE, fillcolor=CORE_ZONE, line_width=0, layer="below")
    fig.add_vrect(x0=CUSP_MIN_SLOPE, x1=2.5, fillcolor=CUSP_ZONE, line_width=0, layer="below")
    counts, _ = np.histogram(np.clip(s["slopes"], 0, 2.5), bins=bins)
    share = 100 * counts / max(len(s["slopes"]), 1)
    fig.add_trace(go.Bar(x=mid, y=share, width=width, marker=dict(color=SAGE, opacity=0.8, line=dict(width=0)),
                         name="our model", customdata=np.c_[bins[:-1], bins[1:], counts, zone],
                         hovertemplate="<b>our model</b><br>slope %{customdata[0]:.2f} to %{customdata[1]:.2f}<br>"
                                       "%{customdata[2]} guesses (%{y:.1f}%)<br>%{customdata[3]}<extra></extra>"))
    for name, fit in (fits or {}).items():
        c, _ = np.histogram(np.clip(fit["slopes"], 0, 2.5), bins=bins)
        label = "NFW fit" if name == "nfw" else "Burkert fit"
        fig.add_trace(go.Scatter(x=mid, y=100 * c / max(len(fit["slopes"]), 1), mode="lines", line_shape="hvh",
                                 line=dict(color="#FFFFFF", width=1.6, dash="dash" if name == "nfw" else "solid"), name=label,
                                 hovertemplate=f"<b>{label}</b><br>slope %{{x:.2f}}<br>%{{y:.1f}}% of its guesses<br>"
                                               f"<i>assumes a {'cusp' if name == 'nfw' else 'core'} from the start</i><extra></extra>"))
    if "truth" in s:
        fig.add_vline(x=s["truth"]["slope_05"], line=dict(color="#FFFFFF", dash="dash", width=1.5))
        fig.add_annotation(x=s["truth"]["slope_05"], y=1, yref="paper", text="true", showarrow=False, yanchor="bottom",
                           font=dict(size=10, color="#FFFFFF"))
    top = float(share.max()) * 1.35
    for x, text in ((0.31, "core"), (1.65, "cusp")):  # core label right of the burkert spike
        fig.add_annotation(x=x, y=top * 0.93, text=text, showarrow=False, xanchor="left" if x < 1 else "center",
                           font=dict(size=11, color=W_SOFT))
    _layout(fig, "core or cusp?", "slope at 0.5 kpc", "share of guesses (%)")
    fig.update_layout(bargap=0, hovermode="x")
    fig.update_xaxes(range=[0, 2.5])
    fig.update_yaxes(range=[0, top])
    return fig
