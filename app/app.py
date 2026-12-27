"""cusp or core? a live demo of the trained model.

    streamlit run app/app.py

every change reruns the real 3-seed network on the chosen galaxy (app/core.py); the plots are drawn from its
posterior draws. only the mcmc, gp and literature columns for sparc galaxies are precomputed (minutes per
galaxy), and they are labelled so.
"""

from __future__ import annotations

import base64
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core  # noqa: E402
import figures  # noqa: E402
import views3d  # noqa: E402
from cuspcore.constants import CORE_MAX_SLOPE, CUSP_MIN_SLOPE  # noqa: E402
from cuspcore.simulator.families import Family  # noqa: E402

st.set_page_config(page_title="Cusp or core? Live inference", layout="wide")
FONTS = core.ROOT / "assets" / "fonts"


def css() -> str:
    faces = "".join(
        f"@font-face {{font-family:'Space Grotesk';font-weight:{w};src:url(data:font/ttf;base64,"
        f"{base64.b64encode((FONTS / f'SpaceGrotesk-{n}.ttf').read_bytes()).decode()}) format('truetype');}}"
        for n, w in (("Regular", 400), ("Medium", 500), ("Bold", 700)))
    return faces + """
    html, body, [class*="css"], .stMarkdown, .stText, button, input, select, label {font-family:'Space Grotesk',sans-serif !important;}
    h1, h2, h3 {font-family:'Space Grotesk',sans-serif !important; letter-spacing:-0.01em; color:#C8C693 !important;}
    .block-container {padding-top:1.6rem; max-width:1300px;}
    /* palette only: carbon #23201B, violet #3F2646, blue #34369B, lavender #7C67A0, sage #C8C693 */
    .hero h1 {font-size:2.5rem; font-weight:700; margin:0; color:#C8C693;}
    .hero p {color:rgba(255,255,255,0.7); font-size:1.05rem; margin:0.3rem 0 1rem 0;}
    /* calm, like the slides: no filled boxes, no rounded corners, one thin rule above each number */
    [data-testid="stSidebar"] {background:#23201B; border-right:1px solid rgba(255,255,255,0.12);}
    .card {border-top:1px solid rgba(255,255,255,0.18); padding:0.7rem 0 0 0; display:flex; flex-direction:column;}
    .card .k {color:rgba(255,255,255,0.6); font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em; line-height:1rem;}
    .card .v {color:rgba(255,255,255,0.92); font-size:1.55rem; font-weight:600; line-height:2.4rem; height:2.4rem; margin-top:0.35rem;
              display:flex; align-items:center; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
    .card .s {color:rgba(255,255,255,0.6); font-size:0.8rem; line-height:1.1rem; margin-top:0.15rem;
              white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
    .badge {font-weight:700; font-size:1.35rem; text-transform:uppercase; letter-spacing:0.04em; color:#C8C693;}
    .step {display:flex; gap:1rem; align-items:flex-start; margin:2.2rem 0 0.6rem 0; min-height:6.5rem;}
    .step .n {flex:none; width:2.2rem; height:2.2rem; border-radius:50%; background:#7C67A0; color:#23201B;
              font-weight:700; display:flex; align-items:center; justify-content:center; margin-top:0.2rem;}
    .step h3 {margin:0; padding:0; font-size:1.35rem;}
    .step p {margin:0.25rem 0 0 0; color:rgba(255,255,255,0.75); max-width:52rem;}
    .live, .pre {color:rgba(255,255,255,0.55); font-size:0.82rem; padding-top:1rem;}
    [data-testid="stExpander"] details {border-radius:0; border-color:rgba(255,255,255,0.15);}
    """


st.markdown(f"<style>{css()}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="loading the 3 trained networks")
def models():
    return core.load_ensemble()


@st.cache_data(show_spinner=False)
def sparc_list() -> list[str]:
    return core.sparc_names()


def galaxy(source: str, name: str, family: Family, seed: int):
    return core.sparc_galaxy(name) if source == "sparc" else core.simulated_galaxy(family, seed)


@st.cache_data(show_spinner=False, max_entries=64)
def run(source: str, name: str, family: Family, seed: int, r_min: float, with_fits: bool):
    """the live computation: galaxy, network posterior, summaries, formula fits. cached per setting."""
    data, info = galaxy(source, name, family, seed)
    if r_min > 0:
        data = core.drop_inner(data, r_min)
    t0 = time.perf_counter()
    samples = core.infer(models(), data)
    summary = core.summarize(samples, data)
    t_net = time.perf_counter() - t0
    fits = core.formula_fits(data) if with_fits else None
    return info, summary, fits, t_net, int(data["n_points"][0])


def card(label: str, value: str, sub: str = "") -> str:
    return f"<div class='card'><div class='k'>{label}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>"


def pct(p: float) -> str:
    """rounded down, so a 94.8% chance never reads as the 95% needed for a call."""
    return f"{int(np.floor(p * 100 + 1e-9))}%"


def badge(call: str) -> str:
    return f"<span class='badge {call}'>{call}</span>"


# sidebar: what to look at
with st.sidebar:
    st.markdown("### Choose a galaxy")
    source = st.radio("source", ["Real galaxy (SPARC)", "Simulated galaxy (true answer known)"], label_visibility="collapsed")
    source = "sparc" if source.startswith("Real") else "sim"
    names = sparc_list()
    name, family, seed = "DDO154", Family.NFW, 1
    if source == "sparc":
        name = st.selectbox("SPARC galaxy", names, index=names.index("DDO154"))
    else:
        family = st.selectbox("halo type", list(core.FAMILY_NAMES), format_func=lambda f: core.FAMILY_NAMES[f], index=1)
        if "seed" not in st.session_state:
            st.session_state.seed = 1
        if st.button("new random galaxy of this type", width="stretch"):
            st.session_state.seed += 1
        seed = st.session_state.seed
        st.caption(f"galaxy number {seed}, drawn from our simulator")
    st.markdown("### Experiment")
    r_min = st.slider("hide the data inside this radius (kpc)", 0.0, 3.0, 0.0, 0.1,
                      help="removes the innermost points and reruns the model: watch the answer become uncertain")
    with_fits = st.checkbox("compare with NFW and Burkert fits", value=True,
                            help="the quick fits many papers quote, each assuming one halo shape")
    st.markdown("---")
    st.caption("The model: a set transformer and flow matching, trained on 500,000 simulated galaxies. "
               "Every change runs it live.")

st.markdown("<div class='hero'><h1>Cusp or core?</h1><p>Is the dark matter at the centre of a galaxy steep (a cusp) "
            "or flat (a core)? Pick a galaxy on the left and follow the four steps.</p></div>", unsafe_allow_html=True)


def step(n: int, title: str, text: str, where=st) -> None:
    where.markdown(f"<div class='step'><span class='n'>{n}</span><div><h3>{title}</h3><p>{text}</p></div></div>",
                unsafe_allow_html=True)


with st.spinner("running the trained networks on this galaxy..."):
    info, s, fits, t_net, n_used = run(source, name, family, seed, r_min, with_fits)

lo, med, hi = (float(x) for x in np.quantile(s["slopes"], [0.16, 0.5, 0.84]))
cols = st.columns(4)
cols[0].markdown(card("answer", badge(s["call"]), "called only if 95% sure"), unsafe_allow_html=True)
cols[1].markdown(card("chance of core", pct(s['p_core']), f"slope below {CORE_MAX_SLOPE}"), unsafe_allow_html=True)
cols[2].markdown(card("chance of cusp", pct(s['p_cusp']), f"slope above {CUSP_MIN_SLOPE}"), unsafe_allow_html=True)
truth = f"true slope {s['truth']['slope_05']:.2f}" if "truth" in s else f"likely range {lo:.2f} to {hi:.2f}"
cols[3].markdown(card("slope at 0.5 kpc", f"{med:.2f}", truth), unsafe_allow_html=True)
st.markdown(f"<p class='live'>{info['name']} &middot; {n_used} data points &middot; 1002 guesses from the trained model "
            f"in {t_net:.1f} s</p>", unsafe_allow_html=True)

c1, c2 = st.columns(2, gap="large")
step(1, "What we measure", "How fast gas orbits at each distance from the centre (white dots). Stars and gas explain "
     "part of it (faint lines); the rest must be dark matter. The sage band shows the curves the model finds possible.", c1)
figures.show(c1, figures.rotation_curve(s))
step(2, "What the model guesses", "1000 guesses of the dark matter slope at 0.5 kpc. Blue zone = core, purple zone = "
     "cusp. Taller bars = more guesses. It answers only when 95% of the guesses agree, otherwise undecided."
     + (" The outlines are two classic formula fits." if fits else ""), c2)
figures.show(c2, figures.slope_distribution(s, fits))

step(3, "The dark matter it found", "Left: how much dark matter there is at each radius. Right: how steep it is. "
     "A curve that flattens towards the centre is a core, one that keeps rising is a cusp. The bands show the "
     "uncertainty; the shaded strip is where there is data.")
left, right = st.columns(2)
figures.show(left, figures.density_profile(s))
figures.show(right, figures.slope_profile(s))

step(4, "See the shape", "Height = how much dark matter there is, from the edge (2 kpc) to the centre. A cusp keeps "
     "rising into a sharp spike; a core levels off into a flat top. The middle one is this galaxy: which does it look "
     "like? It shows the model's middle guess; the answer at the top says how sure it is. Drag to rotate.")
st.plotly_chart(views3d.shape_figure(s), width="stretch")
with st.expander("Rotate this galaxy's halo in 3D"):
    st.plotly_chart(views3d.halo_figure(s), width="stretch")

if fits:
    st.markdown("### Why not just fit a formula?")
    fcols = st.columns(3)
    fcols[0].markdown(card("our model (no shape assumed)", badge(s["call"]), f"core {pct(s['p_core'])}, cusp {pct(s['p_cusp'])}"),
                      unsafe_allow_html=True)
    for col, key, label in ((fcols[1], "nfw", "NFW fit (assumes a cusp)"), (fcols[2], "burkert", "Burkert fit (assumes a core)")):
        f = fits[key]
        col.markdown(card(label, badge(f["call"]), f"core {pct(f['p_core'])}, cusp {pct(f['p_cusp'])}"), unsafe_allow_html=True)
    st.markdown("<p class='live'>Each formula mostly returns the shape it assumes, often with confidence. "
                "Our model only answers when the data decide.</p>", unsafe_allow_html=True)

with st.expander("Try this"):
    st.markdown(
        "- Choose **Simulated galaxy**, pick a cusp type such as NFW, and check the answer against the true slope.\n"
        "- Slide **hide the data inside** up to 1 kpc: without points near the centre the answer becomes undecided, "
        "because nobody can tell.")
with st.expander("Limits of this model"):
    st.markdown(
        "- It assumes gas moves in circles. Real gas can also swirl, which can fake a core.\n"
        "- It learned from simulated galaxies, so it is only as good as that simulator.\n"
        "- For real galaxies there is no answer key; we compare with other studies instead.")
