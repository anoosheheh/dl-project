"""cusp or core? a live demo of the trained model.

    streamlit run app/app.py

every change reruns the real 3-seed network on the chosen galaxy (app/core.py); the plots are drawn from its
posterior draws. only the mcmc, gp and literature columns for sparc galaxies are precomputed (minutes per
galaxy), and they are labelled so.
"""

from __future__ import annotations

import base64
import html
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
    /* sidebar: a darker plain panel, square controls, quiet labels */
    [data-testid="stSidebar"] {background:#191713 !important; border-right:1px solid rgba(255,255,255,0.08);}
    [data-testid="stSidebarUserContent"] {padding-top:1.2rem !important; padding-bottom:1rem !important;}
    [data-testid="stSidebarHeader"] {height:2rem; min-height:2rem; padding:0.5rem 1rem 0 1rem;}
    [data-testid="stSidebar"] h3 {font-size:0.78rem !important; text-transform:uppercase; letter-spacing:0.12em;
        color:#C8C693 !important; margin:0.9rem 0 0.3rem 0 !important; padding:0 !important;}
    [data-testid="stSidebar"] [data-baseweb="select"] > div {background:#23201B; border-color:rgba(255,255,255,0.18);}
    [data-testid="stSelectbox"] *, [data-baseweb="popover"] * {border-radius:0 !important;}
    [data-testid="stSidebar"] [data-testid^="stBaseButton"] {border-radius:0; background:transparent; border:1px solid rgba(255,255,255,0.25);}
    [data-testid="stSidebar"] [data-testid^="stBaseButton"]:hover {border-color:#C8C693; color:#C8C693;}
    [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebar"] [data-testid="stTooltipIcon"] button,
    [data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] {border:none !important; background:transparent !important;}
    [data-testid="stSidebar"] hr {border-color:rgba(255,255,255,0.08); margin:0.8rem 0;}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:rgba(255,255,255,0.5); line-height:1.4;}
    .card {border-top:1px solid rgba(255,255,255,0.18); padding:0.7rem 0 0 0; display:flex; flex-direction:column;}
    .card .k {color:rgba(255,255,255,0.6); font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em; line-height:1rem;}
    .card .v {color:rgba(255,255,255,0.92); font-size:1.55rem; font-weight:600; line-height:2.4rem; height:2.4rem; margin-top:0.35rem;
              display:flex; align-items:center; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
    .card .s {color:rgba(255,255,255,0.6); font-size:0.8rem; line-height:1.1rem; margin-top:0.15rem;
              white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
    .badge {font-weight:700; font-size:1.35rem; text-transform:uppercase; letter-spacing:0.04em; color:#C8C693;}
    .step {display:flex; gap:1rem; align-items:flex-start; margin:2.2rem 0 0.6rem 0; min-height:8.6rem;}
    .step .n {flex:none; width:2.2rem; height:2.2rem; border-radius:50%; background:#7C67A0; color:#23201B;
              font-weight:700; display:flex; align-items:center; justify-content:center; margin-top:0.2rem;}
    .step h3 {margin:0; padding:0; font-size:1.35rem;}
    .step p {margin:0.25rem 0 0 0; color:rgba(255,255,255,0.75); max-width:52rem;}
    .verdict {font-size:1.1rem; color:rgba(255,255,255,0.9); text-align:center; margin:0.2rem 0 1rem 0;}
    .verdict b {color:#C8C693;}
    .live, .pre {color:rgba(255,255,255,0.55); font-size:0.82rem; padding-top:1rem;}
    [data-testid="stExpander"] details {border-radius:0 !important; border-color:rgba(255,255,255,0.15);}
    [data-testid="stExpander"] summary, [data-testid="stExpander"] details > div {border-radius:0 !important; background:transparent !important;}
    [data-testid="stExpander"] summary:hover {color:#C8C693;}
    /* small ? next to a word: hover it for a plain explanation */
    .q {display:inline-flex; align-items:center; justify-content:center; width:1.05rem; height:1.05rem; margin-left:0.45rem;
        border:1px solid rgba(255,255,255,0.45); border-radius:50%; color:rgba(255,255,255,0.75); font-size:0.7rem;
        font-weight:600; cursor:help; position:relative; vertical-align:middle; text-transform:none; letter-spacing:0;}
    .q:hover {border-color:#C8C693; color:#C8C693;}
    .q:hover::after {content:attr(data-tip); position:absolute; left:0; top:1.5rem; width:18rem; z-index:1000;
        background:#23201B; border:1px solid rgba(255,255,255,0.3); color:rgba(255,255,255,0.92); padding:0.6rem 0.75rem;
        font-size:0.82rem; line-height:1.2rem; font-weight:400; white-space:normal; text-align:left; font-family:'Space Grotesk',sans-serif;}
    [data-testid="stHeaderActionElements"], .head h3 a, .step h3 a {display:none !important;}
    .key {text-align:center; color:rgba(255,255,255,0.7); font-size:0.85rem; margin:-0.4rem 0 0.4rem 0;}
    .key i {display:inline-block; width:0.7rem; height:0.7rem; margin:0 0.35rem 0 0.9rem; vertical-align:-0.05rem;}
    .q.r:hover::after {left:auto; right:0;}
    .head {display:flex; align-items:center; margin:2rem 0 0.4rem 0;}
    .head h3 {margin:0; padding:0;}
    .glossary dt {color:#C8C693; font-weight:600; margin-top:0.5rem;}
    .glossary dd {margin:0 0 0 0; color:rgba(255,255,255,0.8);}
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


def q(tip: str, right: bool = False) -> str:
    """a small ? that shows a plain explanation on hover. right=True opens it to the left, for the right edge."""
    return f"<span class='q{' r' if right else ''}' data-tip='{html.escape(tip, quote=True)}'>?</span>"


def heading(title: str, tip: str) -> None:
    st.markdown(f"<div class='head'><h3>{title}</h3>{q(tip)}</div>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=32)
def charts(source: str, name: str, family: Family, seed: int, r_min: float, with_fits: bool) -> dict:
    """the plotly figures for one setting, built once and reused on every rerun (clicks, checkboxes)."""
    _, s, fits, _, _ = run(source, name, family, seed, r_min, with_fits)
    return {"rotation": figures.rotation_curve(s), "guesses": figures.slope_distribution(s, fits),
            "density": figures.density_profile(s), "slope": figures.slope_profile(s), "shape": views3d.shape_figure(s)}


@st.cache_data(show_spinner=False, max_entries=64)
def halo_chart(source: str, name: str, family: Family, seed: int, r_min: float, with_fits: bool, layers: tuple):
    _, s, _, _, _ = run(source, name, family, seed, r_min, with_fits)
    return views3d.halo_figure(s, dict(layers))


def card(label: str, value: str, sub: str = "", tip: str = "", right: bool = False) -> str:
    label = label + (q(tip, right) if tip else "")
    return f"<div class='card'><div class='k'>{label}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>"


def pct(p: float) -> str:
    """rounded down, so a 94.8% chance never reads as the 95% needed for a call."""
    return f"{int(np.floor(p * 100 + 1e-9))}%"


def badge(call: str) -> str:
    return f"<span class='badge {call}'>{call}</span>"


# sidebar: what to look at
with st.sidebar:
    st.markdown("### Choose a galaxy")
    source = st.radio("source", ["Real galaxy (SPARC)", "Simulated galaxy (true answer known)"], label_visibility="collapsed",
                      help="Real galaxies are measured by telescopes, so nobody knows the true answer. Simulated galaxies "
                           "come from our simulator, so you can check if the model got it right.")
    source = "sparc" if source.startswith("Real") else "sim"
    names = sparc_list()
    name, family, seed = "DDO154", Family.NFW, 1
    if source == "sparc":
        name = st.selectbox("SPARC galaxy", names, index=names.index("DDO154"),
                            help="SPARC is a catalogue of 175 real galaxies with measured rotation curves. DDO154 is a "
                                 "small galaxy that is a classic test case.")
    else:
        family = st.selectbox("halo type", list(core.FAMILY_NAMES), format_func=lambda f: core.FAMILY_NAMES[f], index=1,
                              help="The true dark matter shape we give the fake galaxy. NFW is a cusp; Burkert and "
                                   "pseudo-isothermal are cores. The model does not see this choice.")
        if "seed" not in st.session_state:
            st.session_state.seed = 1
        if st.button("new random galaxy of this type", width="stretch",
                     help="Same halo type, but new random stars, size, distance, tilt and noise."):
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
            "or flat (a core)? Pick a galaxy on the left and follow the four steps. Hover any <span class='q' style='cursor:default'>?</span> "
            "for a simple explanation.</p></div>", unsafe_allow_html=True)

with st.expander("New here? The key words in one minute"):
    st.markdown("""<dl class='glossary'>
<dt>Dark matter</dt><dd>Invisible mass. We only notice it because it pulls on stars and gas.</dd>
<dt>Rotation curve</dt><dd>How fast gas and stars orbit at each distance from the centre. Faster orbits need more mass.</dd>
<dt>kpc</dt><dd>Kiloparsec, a distance unit for galaxies: about 3,260 light years.</dd>
<dt>Cusp and core</dt><dd>A cusp: dark matter keeps getting denser all the way into the centre. A core: it goes flat near the centre.</dd>
<dt>Slope</dt><dd>One number for how fast the dark matter gets denser toward the centre, read at 0.5 kpc. Below 0.5 is a core, above 0.8 a cusp.</dd>
<dt>1000 guesses</dt><dd>The model does not give one answer. It gives 1000 possible answers that all fit the data. Their spread is the uncertainty.</dd>
<dt>The 95% rule</dt><dd>We only say cusp or core if at least 95% of the guesses agree. Otherwise we say undecided, which is honest, not a failure.</dd>
<dt>NFW and Burkert</dt><dd>Two classic formulas. NFW is always a cusp, Burkert is a core. Fitting one of them decides the answer before looking.</dd>
<dt>The model</dt><dd>A set transformer reads the measured points; flow matching turns random noise into the 1000 guesses. Trained on 500,000 fake galaxies.</dd>
</dl>""", unsafe_allow_html=True)


def step(n: int, title: str, text: str, where=st, tip: str = "", right: bool = False) -> None:
    title = f"<span style='display:inline-flex;align-items:center'>{title}{q(tip, right) if tip else ''}</span>"
    where.markdown(f"<div class='step'><span class='n'>{n}</span><div><h3>{title}</h3><p>{text}</p></div></div>",
                unsafe_allow_html=True)


with st.spinner("running the trained networks on this galaxy..."):
    info, s, fits, t_net, n_used = run(source, name, family, seed, r_min, with_fits)
    figs = charts(source, name, family, seed, r_min, with_fits)

lo, med, hi = (float(x) for x in np.quantile(s["slopes"], [0.16, 0.5, 0.84]))
cols = st.columns(4)
best = max(s["p_core"], s["p_cusp"])
why = "called only if 95% sure" if s["call"] != "undecided" else f"needs 95%, best is {pct(best)}"
cols[0].markdown(card("answer", badge(s["call"]), why,
                              "CORE or CUSP only if at least 95% of the 1000 guesses agree. Otherwise UNDECIDED: the data "
                              "cannot tell, and the model says so instead of guessing."), unsafe_allow_html=True)
cols[1].markdown(card("chance of core", pct(s['p_core']), f"slope below {CORE_MAX_SLOPE}",
                              "The share of the 1000 guesses with a slope below 0.5, a flat centre. Rounded down, so it "
                              "never shows 95% unless it really is."), unsafe_allow_html=True)
cols[2].markdown(card("chance of cusp", pct(s['p_cusp']), f"slope above {CUSP_MIN_SLOPE}",
                              "The share of the 1000 guesses with a slope above 0.8, a steep centre. Guesses between 0.5 "
                              "and 0.8 count for neither."), unsafe_allow_html=True)
truth = f"true slope {s['truth']['slope_05']:.2f}" if "truth" in s else f"likely range {lo:.2f} to {hi:.2f}"
cols[3].markdown(card("slope at 0.5 kpc", f"{med:.2f}", truth,
                              "The middle guess. 0 means flat, 1 is the classic cusp. The likely range holds the middle "
                              "68% of the guesses (for a simulated galaxy we show the true value instead).", right=True), unsafe_allow_html=True)
st.markdown(f"<p class='live'>{info['name']} &middot; {n_used} data points &middot; 1002 guesses from the trained model "
            f"in {t_net:.1f} s{q('3 copies of the network, trained from different random starts, give 334 guesses each. Pooling them makes the answer more stable.')}</p>", unsafe_allow_html=True)

c1, c2 = st.columns(2, gap="large")
step(1, "What we measure", "How fast gas orbits at each distance from the centre (white dots). Stars and gas explain "
     "part of it (faint lines); the rest must be dark matter. The sage band shows the curves the model finds possible.", c1,
     "Error bars on the dots show how unsure each measurement is. Gas and stars are known from light, but how heavy "
     "the stars are (M/L) is not, so the model guesses that too.")
figures.show(c1, figs["rotation"])
step(2, "What the model guesses", "1000 guesses of the dark matter slope at 0.5 kpc. Blue zone = core, purple zone = "
     "cusp. Taller bars = more guesses. It answers only when 95% of the guesses agree, otherwise undecided."
     + (" The white lines are two classic formula fits (dashed NFW, solid Burkert)." if fits else ""), c2,
     "This is a histogram: each bar counts how many guesses landed at that slope. A narrow pile inside one zone "
     "means sure; a wide spread across zones means undecided.", right=True)
figures.show(c2, figs["guesses"])

step(3, "The dark matter it found", "Left: how much dark matter there is at each radius. Right: how steep it is. "
     "A curve that flattens towards the centre is a core, one that keeps rising is a cusp. The bands show the "
     "uncertainty; the shaded strip is where there is data.",
     tip="Density = how much dark matter per volume. Slope = how fast that density rises toward the centre. Outside "
         "the shaded strip there are no measured points, so the bands get wider there.")
left, right = st.columns(2)
figures.show(left, figs["density"])
figures.show(right, figs["slope"])

step(4, "See the shape", "Height = how much dark matter there is, from 2 kpc in to the centre. A cusp rises into a "
     "sharp spike; a core levels off into a flat top. On the right are this galaxy's steepest and flattest likely "
     "shapes (95% of the guesses lie between them). The white ring is 0.5 kpc, where the call is made. Drag to rotate.",
     tip="Steepest likely = the guess steeper than 95% of the others; flattest likely = flatter than 95%. If both "
         "look the same kind, the model is sure.")
figures.show(st, figs["shape"])
st.markdown("<p class='key'><i style='background:#34369B'></i>core-like<i style='background:#7C67A0'></i>cusp-like"
            "<i style='background:#C8C693'></i>in between<i style='border:2px solid #FFFFFF;border-radius:50%;"
            "width:0.6rem;height:0.6rem'></i>0.5 kpc</p>", unsafe_allow_html=True)
lr = views3d.likely_range(s)
ks, kf = views3d.shape_kind(lr["steepest"][1])[0], views3d.shape_kind(lr["flattest"][1])[0]
if ks == kf == "in between":
    verdict = f"Both likely shapes are in between, neither a clear spike nor a flat top: <b>{s['call'].upper()}</b>."
elif ks == kf:
    verdict = f"Both likely shapes are {ks}, so the model is sure: <b>{s['call'].upper()}</b>."
else:
    verdict = (f"The steepest likely shape is {ks}, the flattest is {kf}. They disagree, so the model says "
               f"<b>{s['call'].upper()}</b>.")
st.markdown(f"<p class='verdict'>{verdict}</p>", unsafe_allow_html=True)
heading("Explore the halo in 3D", "Dark matter gets denser toward the centre in every galaxy. The difference: in a "
        "cusp the dots pile into a tight knot at the very middle; in a core they fill the centre evenly. Note: a ball "
        "always looks a bit thicker in the middle because you look through more of it.")
st.markdown("<p class='live' style='padding-top:0'>Each dot is a bit of this galaxy's dark matter: where there is "
            "more dark matter, the dots are more crowded. Yellow dots are in the centre (inside 0.5 kpc), where cusp or "
            "core is decided. A cusp packs them into a tight knot at the very middle, a core spreads them evenly. "
            "Drag to rotate, scroll to zoom.</p>", unsafe_allow_html=True)
@st.fragment
def explore() -> None:
    """the 3d cloud and its checkboxes: ticking a box reruns only this part of the page."""
    opts = [("centre", "highlight the centre", True), ("data", "show where we measured", False)]
    if "truth" in s:
        opts.append(("truth", "show the true halo next to it", False))
    boxes = st.columns([1] * len(opts) + [4 - len(opts)])
    tips = {"centre": "Colour the dots inside 0.5 kpc yellow, the region where cusp or core is decided.",
            "data": "Dotted rings at the radii where the telescope measured speeds. Few rings near the middle means the "
                    "centre is poorly measured.",
            "truth": "The real halo we put into this simulated galaxy, to compare with what the model found."}
    show = {key: box.checkbox(label, value=on, key=f"layer_{key}", help=tips[key])
            for box, (key, label, on) in zip(boxes, opts)}
    figures.show(st, halo_chart(source, name, family, seed, r_min, with_fits, tuple(sorted(show.items()))))


explore()

if fits:
    heading("Why not just fit a formula?", "Many papers fit one fixed formula. NFW can only make a cusp and Burkert "
            "a core, so the formula you pick decides the answer. On 119 real galaxies, NFW called all 119 cusps and "
            "Burkert called 92 cores.")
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
        "because nobody can tell.\n"
        "- Pick **DDO154** and compare our answer with the NFW and Burkert fits below: the formulas disagree, "
        "our model only answers if the data decide.\n"
        "- In the 3D view, tick **show where we measured**: see how few points sit inside the yellow centre.")
with st.expander("Limits of this model"):
    st.markdown(
        "- It assumes gas moves in circles. Real gas can also swirl, which can fake a core.\n"
        "- It learned from simulated galaxies, so it is only as good as that simulator.\n"
        "- For real galaxies there is no answer key; we compare with other studies instead.\n"
        "- Most real galaxies come out undecided: they have too few points near the centre.")
