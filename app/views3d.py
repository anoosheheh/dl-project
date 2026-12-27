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
from cuspcore.simulator.theta import IDX, halo_profile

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


def halo_figure(s: dict, show: dict, n: int = 8000, r_max: float = 2.0) -> go.Figure:
    """the inner r_max kpc of this galaxy's halo as a cloud of points whose density follows the dark matter density,
    with the true halo next to it for a simulated galaxy. the points inside 0.5 kpc can be highlighted: a cusp
    shows a crowded bright centre, a core only a few bright points."""
    from plotly.subplots import make_subplots
    r = s["r_grid"]
    clouds = [("this galaxy", s["density"]["median"])]
    if show.get("truth") and "truth" in s:
        clouds.append(("true halo", s["truth"]["density"]))
    k = len(clouds)
    titles = []
    fig = make_subplots(rows=1, cols=k, specs=[[{"type": "scene"}] * k], horizontal_spacing=0.0,
                        subplot_titles=[" "] * k)
    t = np.linspace(0, 2 * np.pi, 120)
    for i, (name, rho) in enumerate(clouds, start=1):
        xyz, _ = halo_points(r, rho, r_max, n, np.random.default_rng(i))
        xyz = np.round(xyz, 3)
        inside = np.linalg.norm(xyz, axis=1) < CLASSIFY_RADIUS_KPC
        if not show.get("centre"):
            inside = np.zeros(len(xyz), dtype=bool)
        titles.append(f"{name}<br><span style='font-size:13px;color:#FFFFFF'>{np.mean(np.linalg.norm(xyz, axis=1) < CLASSIFY_RADIUS_KPC):.0%} of dots in the centre</span>")
        fig.add_trace(go.Scatter3d(x=xyz[~inside, 0], y=xyz[~inside, 1], z=xyz[~inside, 2], mode="markers",
                                   showlegend=False, hoverinfo="skip",
                                   marker=dict(size=1.6, color=LAVENDER, opacity=0.35)), row=1, col=i)
        fig.add_trace(go.Scatter3d(x=xyz[inside, 0], y=xyz[inside, 1], z=xyz[inside, 2], mode="markers",
                                   showlegend=False, hoverinfo="skip",
                                   marker=dict(size=2.6, color=SAGE, opacity=0.95)), row=1, col=i)
        if show.get("data") and name == "this galaxy":
            for ro in s["r_obs"][s["r_obs"] <= r_max]:
                fig.add_trace(go.Scatter3d(x=ro * np.cos(t), y=ro * np.sin(t), z=0 * t, mode="lines", showlegend=False,
                                           hovertemplate=f"measured at {ro:.2f} kpc<extra></extra>",
                                           line=dict(color="#FFFFFF", width=2, dash="dot")), row=1, col=i)
        lim = [-r_max, r_max]
        # a faint kpc grid, like a star chart, so size and depth read at a glance
        grid = dict(range=lim, showgrid=True, gridcolor="#3A3835", gridwidth=1, zeroline=False,
                    showbackground=True, backgroundcolor="#2A2722", showline=False, showspikes=False,
                    tickvals=[-2, -1, 0, 1, 2], tickfont=dict(size=9, color="rgba(255,255,255,0.45)"),
                    title=dict(text="kpc", font=dict(size=10, color="rgba(255,255,255,0.45)")))
        fig.update_scenes(dict(xaxis=grid, yaxis=grid, zaxis=grid, bgcolor=BG, aspectmode="cube",
                               camera=dict(eye=dict(x=1.35, y=1.35, z=0.85))), row=1, col=i)
    for ann, text in zip(fig.layout.annotations, titles):
        ann.update(text=text, font=dict(family=FONT["family"], color=SAGE, size=16))
    fig.update_layout(paper_bgcolor=BG, font=FONT, height=560, margin=dict(l=0, r=0, t=70, b=0))
    return fig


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


def _surface(r_grid: np.ndarray, rho: np.ndarray, r_max: float):
    """the density as a height map over the disk plane: log10 rho relative to its value at r_max."""
    r = np.geomspace(0.05, r_max, 46)  # fewer grid points: same look, a much lighter page
    phi = np.linspace(0, 2 * np.pi, 49)
    rr, pp = np.meshgrid(r, phi)
    logd = np.interp(np.log10(r), np.log10(r_grid), np.log10(rho))
    z = np.tile(logd - logd[-1], (phi.size, 1))
    return np.round(rr * np.cos(pp), 3), np.round(rr * np.sin(pp), 3), np.round(z, 3)


def shape_kind(slope: float) -> tuple[str, str]:
    """what a single shape looks like at 0.5 kpc, with its colour: the same thresholds as the call."""
    if slope < CORE_MAX_SLOPE:
        return "core-like", BLUE
    if slope > CUSP_MIN_SLOPE:
        return "cusp-like", LAVENDER
    return "in between", SAGE


def likely_range(s: dict) -> dict:
    """the steepest and flattest likely shapes: the draws at the 95th and 5th percentile of the slope at 0.5 kpc.
    the call needs 95% of the draws on one side, so both are core-like exactly when the call is core (and cusp)."""
    order = np.argsort(s["slopes"])
    k = lambda q: order[int(round(q * (len(order) - 1)))]
    idx = {"steepest": k(0.95), "flattest": k(0.05)}
    return {name: (s["samples"][i], float(s["slopes"][i])) for name, i in idx.items()}


def shape_figure(s: dict, r_max: float = 2.0) -> go.Figure:
    """a textbook cusp, a textbook core, then this galaxy's steepest and flattest likely shapes, as 3d height maps
    (log density from r_max in to the centre): a cusp is a spike, a core a flat top. the white ring is 0.5 kpc."""
    from plotly.subplots import make_subplots
    r = s["r_grid"]
    cusp = 1 / ((r / 5.0) * (1 + r / 5.0) ** 2)
    core_ = 1 / ((1 + r / 2.0) * (1 + (r / 2.0) ** 2))
    lr = likely_range(s)
    steep, flat = halo_profile(np.stack([lr["steepest"][0], lr["flattest"][0]]), r)["rho"]
    k_steep, k_flat = shape_kind(lr["steepest"][1]), shape_kind(lr["flattest"][1])
    panels = (("typical cusp", cusp, LAVENDER, "a spike"), ("typical core", core_, BLUE, "a flat top"),
              ("steepest likely", steep, k_steep[1], f"looks {k_steep[0]}"),
              ("flattest likely", flat, k_flat[1], f"looks {k_flat[0]}"))
    fig = make_subplots(rows=1, cols=4, specs=[[{"type": "scene"}] * 4], horizontal_spacing=0.0)
    # two pairs with a gap between them: textbook shapes, then this galaxy
    domains = ([0.0, 0.235], [0.235, 0.47], [0.53, 0.765], [0.765, 1.0])
    surfaces = [_surface(r, rho, r_max) for _, rho, _, _ in panels]
    top = max(float(z.max()) for _, _, z in surfaces)
    t = np.linspace(0, 2 * np.pi, 90)
    for i, ((_, rho, colour, _), (x, y, z)) in enumerate(zip(panels, surfaces), start=1):
        fig.add_trace(go.Surface(x=x, y=y, z=z, colorscale=[[0, colour], [1, colour]], showscale=False, hoverinfo="skip",
                                 lighting=dict(ambient=0.55, diffuse=0.8, specular=0.15, roughness=0.6),
                                 lightposition=dict(x=100, y=200, z=300)), row=1, col=i)
        # the ring at 0.5 kpc, drawn on the surface
        z_ring = float(np.interp(np.log10(CLASSIFY_RADIUS_KPC), np.log10(r), np.log10(rho)) - np.interp(np.log10(r_max), np.log10(r), np.log10(rho)))
        fig.add_trace(go.Scatter3d(x=CLASSIFY_RADIUS_KPC * np.cos(t), y=CLASSIFY_RADIUS_KPC * np.sin(t),
                                   z=np.full(t.size, z_ring + top * 0.01), mode="lines", hoverinfo="skip",
                                   showlegend=False, line=dict(color="#FFFFFF", width=5)), row=1, col=i)
        hidden = dict(showticklabels=False, showgrid=False, zeroline=False, showbackground=False, title="")
        fig.update_scenes(dict(xaxis=hidden, yaxis=hidden, zaxis=dict(hidden, range=[0, top * 1.05]),
                               aspectmode="manual", aspectratio=dict(x=1, y=1, z=1.0),
                               camera=dict(eye=dict(x=1.45, y=1.45, z=0.7)), bgcolor=BG), row=1, col=i)
    for i, d in enumerate(domains, start=1):
        fig.layout[f"scene{'' if i == 1 else i}"].domain = dict(x=d, y=[0.08, 0.86])
    mid = [(d[0] + d[1]) / 2 for d in domains]
    head = dict(family=FONT["family"], color="#FFFFFF", size=16)
    note = dict(family=FONT["family"], color="rgba(255,255,255,0.75)", size=14)
    fig.add_annotation(text="textbook shapes", x=(mid[0] + mid[1]) / 2, y=1.0, font=head)
    fig.add_annotation(text=f"this galaxy: <b>{s['call'].upper()}</b>", x=(mid[2] + mid[3]) / 2, y=1.0, font=head)
    for m, (name, _, _, kind) in zip(mid, panels):
        fig.add_annotation(text=name, x=m, y=0.9, font=dict(family=FONT["family"], color=SAGE, size=15))
        fig.add_annotation(text=kind, x=m, y=0.02, font=note)
    fig.update_annotations(xref="paper", yref="paper", showarrow=False, xanchor="center")
    fig.update_layout(paper_bgcolor=BG, font=FONT, height=460, margin=dict(l=0, r=0, t=30, b=10))
    return fig
