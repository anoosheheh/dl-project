"""3d views of the live posterior, with plotly (rotate, zoom, hover).

halo: points drawn so their number density follows the inferred dark matter density rho(r): radii from the
enclosed mass of the posterior median profile, directions uniform on the sphere. a cusp piles points at the
centre, a core spreads them evenly. the disk shows the observed radii, coloured by the model's rotation speed.
posterior: the posterior draws themselves in (inner slope, disk m/l, distance), coloured by class.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from cuspcore.constants import CLASSIFY_RADIUS_KPC, CORE_MAX_SLOPE, CUSP_MIN_SLOPE
from cuspcore.evaluation.posterior_metrics import inner_slope
from cuspcore.simulator.theta import IDX

# palette only, no colour scales: the point density itself shows the profile
BG, VIOLET, BLUE, LAVENDER, SAGE = "#23201B", "#3F2646", "#34369B", "#7C67A0", "#C8C693"
INK, MUTED = "rgba(255,255,255,0.86)", "rgba(255,255,255,0.6)"
FONT = dict(family="Space Grotesk, sans-serif", color=INK)


def halo_points(r_grid: np.ndarray, rho: np.ndarray, r_max: float, n: int, rng: np.random.Generator):
    """n points with number density proportional to rho(r) inside r_max: inverse-cdf sampling of the mass."""
    keep = r_grid <= r_max
    r, d = r_grid[keep], rho[keep]
    dm = 4 * np.pi * r**2 * d * np.gradient(r)
    cdf = np.cumsum(dm)
    cdf /= cdf[-1]
    radii = np.interp(rng.random(n), cdf, r)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * radii[:, None], np.interp(radii, r, np.log10(d))


def _layout(fig: go.Figure, title: str, axes: dict) -> go.Figure:
    axis = lambda t: dict(title=t, backgroundcolor=BG, gridcolor=VIOLET, zerolinecolor=VIOLET,
                          color=MUTED, showbackground=True)
    fig.update_layout(title=dict(text=title, font=dict(size=16, family=FONT["family"], color=SAGE)), paper_bgcolor=BG, font=FONT,
                      scene=dict(xaxis=axis(axes["x"]), yaxis=axis(axes["y"]), zaxis=axis(axes["z"]),
                                 bgcolor=BG, aspectmode=axes.get("aspect", "cube")),
                      legend=dict(bgcolor="rgba(0,0,0,0)", font=FONT, x=0, y=1), margin=dict(l=0, r=0, t=10 if not title else 40, b=0), height=520)
    return fig


def halo_figure(s: dict, n: int = 6000, seed: int = 0, r_max: float = 3.0) -> go.Figure:
    """the inner r_max kpc, where cusp or core is decided; further out every halo looks alike."""
    rng = np.random.default_rng(seed)
    fig = go.Figure()
    halos = [("dark matter (inner 3 kpc)", s["density"]["median"], True, LAVENDER)]
    if "truth" in s:
        halos.append(("true halo", s["truth"]["density"], "legendonly", SAGE))
    for name, rho, visible, colour in halos:
        xyz, _ = halo_points(s["r_grid"], rho, r_max, n, rng)
        fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", name=name, visible=visible,
                                   marker=dict(size=1.8, color=colour, opacity=0.55),
                                   hovertemplate="r = %{customdata:.2f} kpc<extra></extra>",
                                   customdata=np.linalg.norm(xyz, axis=1)))
    # disk: rings at the observed radii; the model's median rotation speed shows on hover
    inner = s["r_obs"] <= r_max
    phi = rng.uniform(0, 2 * np.pi, (int(inner.sum()), 40))
    rr = np.repeat(s["r_obs"][inner][:, None], 40, axis=1)
    speed = np.repeat(s["curve"]["median"][inner][:, None], 40, axis=1)
    fig.add_trace(go.Scatter3d(x=(rr * np.cos(phi)).ravel(), y=(rr * np.sin(phi)).ravel(), z=np.zeros(rr.size),
                               mode="markers", name="where we have data",
                               marker=dict(size=3, color="#FFFFFF", opacity=0.6),
                               hovertemplate="r = %{customdata[0]:.2f} kpc, v = %{customdata[1]:.0f} km/s<extra></extra>",
                               customdata=np.column_stack([rr.ravel(), speed.ravel()])))
    t = np.linspace(0, 2 * np.pi, 120)
    fig.add_trace(go.Scatter3d(x=CLASSIFY_RADIUS_KPC * np.cos(t), y=CLASSIFY_RADIUS_KPC * np.sin(t), z=0 * t,
                               mode="lines", name="0.5 kpc ring",
                               line=dict(color=SAGE, width=6)))
    lim = [-r_max, r_max]
    fig.update_layout(scene=dict(xaxis=dict(range=lim), yaxis=dict(range=lim), zaxis=dict(range=lim)))
    return _layout(fig, "",
                   {"x": "x (kpc)", "y": "y (kpc)", "z": "z (kpc)"})


def posterior_figure(s: dict) -> go.Figure:
    theta = s["samples"]
    slope = inner_slope(theta)
    ml = theta[:, IDX["log10_ml_disk"]]
    dist = theta[:, IDX["log10_dist_factor"]]
    groups = (("core (slope < 0.5)", slope < CORE_MAX_SLOPE, SAGE),  # blue vanishes on the dark 3d background
              ("in between", (slope >= CORE_MAX_SLOPE) & (slope <= CUSP_MIN_SLOPE), MUTED),
              ("cusp (slope > 0.8)", slope > CUSP_MIN_SLOPE, LAVENDER))
    fig = go.Figure()
    for name, mask, colour in groups:
        if mask.any():
            fig.add_trace(go.Scatter3d(x=slope[mask], y=ml[mask], z=dist[mask], mode="markers", name=f"{name}: {mask.mean():.0%}",
                                       marker=dict(size=2.5, color=colour, opacity=0.7),
                                       hovertemplate="slope %{x:.2f}<br>log M/L %{y:.2f}<br>log distance factor %{z:.3f}<extra></extra>"))
    return _layout(fig, "every posterior draw: inner slope against disk M/L and distance",
                   {"x": "inner slope at 0.5 kpc", "y": "log disk M/L", "z": "log distance factor"})


def _slice(r_grid: np.ndarray, rho: np.ndarray, r_max: float, n: int, rng: np.random.Generator, depth: float = 0.3):
    """a thin slab through the centre of the halo, seen face on: x, y of the points with |z| < depth."""
    xyz, _ = halo_points(r_grid, rho, r_max, n, rng)
    keep = np.abs(xyz[:, 2]) < depth
    return xyz[keep, 0], xyz[keep, 1]


def compare_figure(s: dict, n: int = 12000, r_max: float = 2.0) -> go.Figure:
    """this galaxy between a textbook cusp (nfw, r_s = 5 kpc) and a textbook core (burkert, r_0 = 2 kpc).
    same number of points in each; the dots inside 0.5 kpc are highlighted."""
    from plotly.subplots import make_subplots
    r = s["r_grid"]
    cusp = 1 / ((r / 5.0) * (1 + r / 5.0) ** 2)
    core_ = 1 / ((1 + r / 2.0) * (1 + (r / 2.0) ** 2))
    panels = (("a typical cusp", cusp), ("this galaxy", s["density"]["median"]), ("a typical core", core_))
    fig = make_subplots(rows=1, cols=3, subplot_titles=[p[0] for p in panels], horizontal_spacing=0.04)
    t = np.linspace(0, 2 * np.pi, 120)
    for i, (_, rho) in enumerate(panels, start=1):
        rng = np.random.default_rng(i)
        x, y = _slice(r, rho, r_max, n, rng)
        inner = np.hypot(x, y) < CLASSIFY_RADIUS_KPC
        fig.add_trace(go.Scattergl(x=x[~inner], y=y[~inner], mode="markers", showlegend=False, hoverinfo="skip",
                                   marker=dict(size=2, color=LAVENDER, opacity=0.7)), row=1, col=i)
        fig.add_trace(go.Scattergl(x=x[inner], y=y[inner], mode="markers", showlegend=False, hoverinfo="skip",
                                   marker=dict(size=2, color=SAGE, opacity=0.9)), row=1, col=i)
        fig.add_trace(go.Scatter(x=CLASSIFY_RADIUS_KPC * np.cos(t), y=CLASSIFY_RADIUS_KPC * np.sin(t), mode="lines",
                                 showlegend=False, hoverinfo="skip", line=dict(color="#FFFFFF", width=1.5)), row=1, col=i)
        fig.add_annotation(text=f"{inner.mean():.0%} of dots inside the ring", x=0, y=-r_max * 1.12, showarrow=False,
                           font=dict(family=FONT["family"], color=INK, size=13), row=1, col=i)
        ax = dict(range=[-r_max * 1.05, r_max * 1.05], showticklabels=False, showgrid=False, zeroline=False)
        fig.update_xaxes(**ax, row=1, col=i)
        fig.update_yaxes(**ax, row=1, col=i, scaleanchor=f"x{'' if i == 1 else i}", scaleratio=1)
        fig.update_yaxes(range=[-r_max * 1.25, r_max * 1.05], row=1, col=i)
    fig.update_annotations(font=dict(family=FONT["family"], color=SAGE, size=16), selector=dict(y=1.0))
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, font=FONT, height=420, margin=dict(l=0, r=0, t=40, b=0))
    return fig


def _surface(r_grid: np.ndarray, rho: np.ndarray, r_max: float):
    """the density as a height map over the disk plane: log10 rho relative to its value at r_max."""
    r = np.geomspace(0.02, r_max, 70)
    phi = np.linspace(0, 2 * np.pi, 72)
    rr, pp = np.meshgrid(r, phi)
    logd = np.interp(np.log10(r), np.log10(r_grid), np.log10(rho))
    z = np.tile(logd - logd[-1], (phi.size, 1))
    return rr * np.cos(pp), rr * np.sin(pp), z


def shape_figure(s: dict, r_max: float = 2.0) -> go.Figure:
    """a textbook cusp, this galaxy and a textbook core as 3d height maps: a cusp is a spike, a core a flat top."""
    from plotly.subplots import make_subplots
    r = s["r_grid"]
    cusp = 1 / ((r / 5.0) * (1 + r / 5.0) ** 2)
    core_ = 1 / ((1 + r / 2.0) * (1 + (r / 2.0) ** 2))
    call = s["call"].upper()
    panels = (("a typical cusp: a spike", cusp, LAVENDER), (f"this galaxy: {call}", s["density"]["median"], SAGE),
              ("a typical core: a flat top", core_, BLUE))
    fig = make_subplots(rows=1, cols=3, specs=[[{"type": "scene"}] * 3], subplot_titles=[p[0] for p in panels],
                        horizontal_spacing=0.01)
    surfaces = [_surface(r, rho, r_max) for _, rho, _ in panels]
    top = max(float(z.max()) for _, _, z in surfaces)
    for i, ((_, _, colour), (x, y, z)) in enumerate(zip(panels, surfaces), start=1):
        fig.add_trace(go.Surface(x=x, y=y, z=z, colorscale=[[0, colour], [1, colour]], showscale=False, hoverinfo="skip",
                                 lighting=dict(ambient=0.55, diffuse=0.8, specular=0.15, roughness=0.6),
                                 lightposition=dict(x=100, y=200, z=300)), row=1, col=i)
        hidden = dict(showticklabels=False, showgrid=False, zeroline=False, showbackground=False, title="")
        fig.update_scenes(dict(xaxis=hidden, yaxis=hidden, zaxis=dict(hidden, range=[0, top * 1.05]),
                               aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.9),
                               camera=dict(eye=dict(x=1.5, y=1.5, z=0.75)), bgcolor=BG), row=1, col=i)
    fig.update_annotations(font=dict(family=FONT["family"], color=SAGE, size=16))
    fig.update_layout(paper_bgcolor=BG, font=FONT, height=430, margin=dict(l=0, r=0, t=40, b=0))
    return fig
