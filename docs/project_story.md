# Cusp or Core: the whole project, start to end

**Neural Posterior Inference of Cusp and Core Profiles from Galaxy Rotation Curves**
Ushba Fatima (467212) and Anoosheh Arshad (459658) · CS 405 Deep Learning · NUST SEECS · Dr. Daud Abdullah

- Demo: https://cusp-or-core.streamlit.app/
- Code: https://github.com/ushbafatima/dl-project

This file has the full story of the project in the order it should be told, every text that appears on the slides and in the app, the design system, all key numbers, a glossary and likely viva questions. Anything in it can be used to rebuild the slides or the app.

---

## 0. The project in 5 lines

1. **Question:** is the dark matter at the centre of a galaxy shaped like a **cusp** (keeps getting denser) or a **core** (goes flat)?
2. **Input:** a rotation curve (how fast stars and gas move at each distance from the centre).
3. **Method:** a deep learning model trained on 500,000 fake galaxies gives **1000 possible answers** for each galaxy instead of one.
4. **Rule:** read the slope at 0.5 kpc. Below 0.5 is core, above 0.8 is cusp. Make a call only if **95% of the 1000 guesses agree**; otherwise the answer is **undecided**.
5. **Result:** the error bars are honest (0.70 / 0.95 against a target of 0.68 / 0.95), the model is never confidently wrong, and on 119 real galaxies it finds **11 cores, 0 cusps and 108 undecided**.

**Take-home line:** *Most real galaxies cannot decide yet. The ones that can are cores.*

---

## 1. The story flow (17 slides)

| # | Slide | Speaker | One message |
|---|---|---|---|
| 1 | Cover | Ushba | Cusp or core, a model that can say undecided |
| 2 | Rotation curves | Ushba | Galaxies spin too fast, so dark matter exists |
| 3 | The question | Ushba | Simulations say cusp, real small galaxies look like core |
| 4 | Our rule | Ushba | One number: slope at 0.5 kpc, with lines at 0.5 and 0.8 |
| 5 | Why it is hard | Ushba | Formula picked first, star mass unknown, distance and tilt uncertain |
| 6 | Related work | Ushba | 5 recent papers: what they found, what was missing, what we did |
| 7 | Gap analysis | Ushba | We are the only one that fills all 4 gaps |
| 8 | Our approach | Ushba | Learn from fake galaxies, 5 steps |
| 9 | Simulator | Ushba | How the 500,000 fake galaxies are built |
| 10 | How one answer is made | Anoosheh | 1000 guesses, count, 95% rule |
| 11 | The network | Anoosheh | Set transformer + flow matching |
| 12 | Test 1: simulated | Anoosheh | Honest error bars, never confidently wrong |
| 13 | Test 2: FIRE-2 | Anoosheh | Realistic galaxies, finds the core NFW misses |
| 14 | Test 3: SPARC | Anoosheh | 11 core / 0 cusp / 108 undecided |
| 15 | Live demo | Anoosheh | The real model, open and repeatable |
| 16 | Conclusion and limits | Ushba | What we showed and what limits us |
| 17 | Thank you | Both | Questions |

---

## 2. The science, step by step

### 2.1 Rotation curves (slide 2)

**Title:** Galaxies spin too fast for what we can see

**Picture:** a chart of speed (km/s, 0 to 120) against distance from the centre (kpc, 1 to 15).
- Solid light line: the measured speed. It rises, then stays high.
- Dashed line: the speed expected from stars and gas alone. It drops far out.
- Shaded area between them, labelled "the gap = dark matter".

**Steps:**
1. **Measure:** how fast stars and gas move at each distance from the centre.
2. **Compare:** far out the speed stays high, but the visible mass says it should drop.
3. **Conclude:** extra invisible mass must be pulling, and that is dark matter.

**Say:** a rotation curve is the speed of stars and gas at each distance from the centre. The gap between measured and expected is the pull of dark matter. This chart is a sketch, not our data.

### 2.2 The question (slide 3)

**Title:** The question: cusp or core?

**Picture:** a chart of the amount of dark matter against distance (0.1 to 10 kpc, log scale).
- Lavender line: "cusp: keeps rising" into the centre.
- Blue line: "core: goes flat".
- Far out: "the same".

**Text:**
- **Cusp:** keeps getting denser into the centre. Simulations predict this (NFW).
- **Core:** goes flat at the centre. Many small galaxies look like this (Burkert).
- **The problem:** simulations say cusp, but real small galaxies often look like a core. Is this real, caused by stars, or an analysis mistake?

**Say:** this is the cusp-core problem. One possible cause is exploding stars (supernova feedback) pushing dark matter out of the centre. Another is the way the data is analysed. The lines are textbook formulas, not our data.

### 2.3 Our rule (slide 4)

**Title:** Our rule: measure one number, the slope

- **Slope** means how fast dark matter gets denser toward the centre, read at **0.5 kpc**.
- Number line from 0 to 1.8, split at 0.5 and 0.8: **CORE** below 0.5 | **in between** | **CUSP** above 0.8.
- Textbook cores (2 kpc or wider) give 0 to 0.32. Textbook cusps give 1.05 to 1.67.
- So the two lines sit safely between textbook cores and textbook cusps.
- **Why 0.5 kpc?** It is close to the centre, where cusp and core differ, but most galaxies still have measured points there.
- **Fair?** Both lines were fixed before we saw any results.

Technically the slope is gamma = minus d ln(density) / d ln(radius). A gamma of 1 is NFW-like, 0 is perfectly flat.

### 2.4 Why the usual answer cannot be trusted (slide 5)

1. **The shape is picked first.**
   - On the same 119 real galaxies, NFW gives 119 cusps and Burkert gives 92 cores.
   - NFW can only give a cusp and Burkert mostly gives a core, so the formula decides the answer, not the data.
2. **Star mass is not known.**
   - Star mass = light × M/L (mass-to-light ratio). We see the light, but M/L is uncertain.
   - Heavier stars leave less room for dark matter in the centre, and that can fake a core.
   - Fixing M/L makes answers look surer than they are.
3. **Distance and tilt are uncertain.**
   - Distance sets the real size and the star mass. Tilt (inclination) corrects the measured speed.
   - Wrong values change the dark matter.

**Bottom line:** a good answer must include all of this uncertainty.

### 2.5 Related work (slide 6)

All five are peer-reviewed and published in 2025 or 2026.

| Paper | Found | Missing | We |
|---|---|---|---|
| Mancera Piña et al. 2026, A&A 716 A4 | exploding stars turn cusps into cores | never tested on a method | FIRE-2 test |
| Hayashi, Kaneda, Mori, Shinozaki 2026, PASJ 78, 745 to 763 | 115 real galaxies with a free slope | one formula, untested error bars | flexible shape; their results are our outside check |
| Williams, Hjorth, Skillman 2025, JCAP | 96 galaxies, 56 cores | never says undecided | we allow undecided |
| Dado, Oman et al. 2026, MNRAS | moving gas fakes cores | methods assume circles | we test its effect rather than fix it; it is our main limit |
| Alokda, Porciani, Eggemeier 2026, A&A 714 A66 | a model can pass overall but fail on single galaxies | models only tested on all galaxies together | we also test single galaxies (FIRE-2) |

**Say:** read each row as one sentence: they found this, this was missing, so we did this.

### 2.6 Gap analysis (slide 7)

| | No shape picked first | Star mass, distance, tilt in the error bar | Can say undecided | Error bars tested |
|---|---|---|---|---|
| Single-formula fits (NFW, Burkert) | ✗ no, fixed | ✗ no, often fixed | ✗ no | ✗ no, rarely tested |
| Free-slope fits (Hayashi 2026, Williams 2025) | ~ partly, one formula family | ✓ yes | ~ partly, not in Williams | ✗ no, not shown |
| **This project** (neural posterior) | ✓ yes, flexible shape | ✓ yes, all together | ✓ yes, 95% rule | ✓ yes, 6 kinds of test |

**Bottom line:** our project is the only one that fills all four gaps.

---

## 3. Our method

### 3.1 Approach (slide 8)

**Title:** Our approach: learn the answer from simulated galaxies

Five boxes in a row (boxes 3 and 4 are bracketed as "the deep learning model"):
1. **Simulator:** 500,000 fake galaxies with known answers
2. **Rotation curve:** speeds, errors, gas and stars
3. **Set transformer:** reads any number of points
4. **Flow matching:** 1000 guesses of 13 numbers
5. **Answer:** core, cusp or undecided

**Note:** trained once on fake galaxies. Real SPARC galaxies are used only for testing.

**Key facts:**
- 500,000 fake galaxies with known answers
- 13 numbers learned together: shape, M/L, distance, tilt
- about 40 ms per galaxy, instead of minutes for MCMC

This is called **neural posterior estimation (NPE)**, also known as **simulation-based inference**. We cannot write down the likelihood easily, but we can simulate, so the network learns the posterior directly from simulations. It is trained once and is then fast for every new galaxy (amortized).

### 3.2 The simulator (slide 9)

**Title:** How we make the fake galaxies

**Picture:** one fake galaxy with labelled parts: dark matter halo, disk of stars, bulge, gas, tilt.

1. **Stars:** a disk always; a bulge only if the galaxy is bright.
2. **Star weight:** a random M/L for the disk and for the bulge.
3. **Halo size:** set from the star mass (halo mass from the stellar mass relation, concentration from the Dutton and Macciò relation, with scatter).
4. **Centre shape:** chosen at random from 6 options:
   - a free-form curve (35%)
   - NFW, Burkert, Einasto, pseudo-isothermal and coreNFW (13% each)
5. **Gas, distance, tilt:** catalogue values are made slightly off, like real data.
   - Inclination: catalogue value 25 to 89 degrees, error 1 to 10 degrees.
   - Relative distance error: 0.02 to 0.32.
6. **Rotation curve:** add all the pulls, add noise, save the true answers.
   - 4 to 120 radii, spaced like SPARC.
   - Galaxies faster than 450 km/s are redrawn.

**Footer:** × 500,000 galaxies · a 7th shape (DC14) kept hidden for testing · no real galaxies in training

**How the shape is stored (the 13 numbers):**
- **8 slope points ("knots")** at 0.25, 0.5, 1, 2, 4, 8, 16 and 32 kpc, joined by a smooth monotone curve (PCHIP).
  - The slope may only get steeper going outward.
  - The inner slope is at most 2, and every slope is at most 4.
  - Because of this, any 8 values form a valid profile, and NFW, Burkert or any other shape can be written this way.
- **Density at 1 kpc** (sets the amount of dark matter)
- **Disk M/L**
- **Bulge M/L**
- **Distance** (correction factor)
- **Tilt** (inclination offset)

**Extra test sets only** (never used in normal training):
- lowered inner speeds
- non-circular gas motions (up to 6 km/s)
- wrongly quoted errors

These are also used to train the separate "sensitivity model".

### 3.3 How one answer is made (slide 10)

**Title:** How one answer is made

**Picture:** a histogram of the 1000 guessed slopes for one galaxy, with the CORE zone (below 0.5) and CUSP zone (above 0.8) shaded. Label: "97% core of the 1000 guesses → call: CORE". Axis: 0, 0.5, 0.8, 1.8 = slope at 0.5 kpc.

1. **Read** one rotation curve in.
2. **Guess** 1000 possible slopes, all of which fit the data.
3. **Count:** below 0.5 = core · above 0.8 = cusp.
4. **Decide:** if 95% or more agree, make the call; otherwise say undecided.

**Footer:** The guesses also give a 68% and a 95% range · honest ranges = the truth lands inside them 68% and 95% of the time.

**Why 95%?** It keeps wrong calls rare. Saying undecided is better than being wrong.

### 3.4 The network (slide 11)

**Title:** The network

**Diagram, left to right:**
- **Rotation curve** (any number of points)
- → **Set transformer**: reads all the points; order does not matter
- → **64 numbers**: a summary of the galaxy
- → **Flow matching**: noise → guesses; it learns to reshape noise
- → **1000 guesses**, each with 13 numbers: 8 slope points · density · 2 M/L · distance · tilt

The set transformer and flow matching are bracketed as "the deep learning model · 0.86 M parameters".

**Why a set transformer?**
- It takes any number of points, in any order, and sees all points together.
- Compared: MLP, CNN, DeepSet, set transformer → set transformer was best.

**Why flow matching?**
- It gives 1000 guesses, not one number, so the model can say undecided.
- Compared: spline flow (NSF), RealNVP, mixture network (MDN), flow matching → flow matching was best.

**Technical details (for questions):**
- **Input per point:**
  - log radius, plus the observed speed, its error, and the gas, disk and bulge speeds
  - every speed is divided by the galaxy's top speed
- **Input per galaxy:**
  - catalogue tilt and its error, and the distance error
  - log speed scale, log last radius, log number of points, bulge flag
  - so the absolute scale is kept
- **Set transformer:** 3 attention layers, 4 heads, width 128, output a 64-number summary.
- **Flow matching head:**
  - an MLP with 4 layers of 256
  - learns a velocity field that moves Gaussian noise to the posterior
  - sampled with 50 RK4 steps
- **Ensemble:** 3 copies trained with different random seeds; their guesses are pooled (about 1002 draws per galaxy).
- **Model selection:** a rule written before comparing, judged on validation only. Pick the best slope RMSE and AUC among models whose coverage is within 3 points of the target.

**Architecture comparison (50k test runs):**

| Model | Slope RMSE | AUC |
|---|---|---|
| MLP + NSF | 0.369 | 0.846 |
| CNN + NSF | 0.363 | 0.874 (coverage 0.59 / 0.89, too narrow) |
| DeepSet + NSF | 0.326 | 0.906 |
| Set transformer + NSF | 0.337 | 0.902 |
| Set transformer + RealNVP | 0.322 | 0.902 |
| Set transformer + MDN | 0.337 | 0.903 |
| **Set transformer + flow matching** | **0.312** | **0.922** |

---

## 4. The tests

### 4.1 Test 1: simulated galaxies with known answers (slide 12)

**Title:** Test 1: simulated galaxies with known answers

**Picture:** a comparison chart of coverage and slope error for each method, with dashed target lines.

- **0.70 / 0.95:** our ranges hold the truth (target 0.68 / 0.95). Best old method (MCMC): 0.55 / 0.77.
- **0%** confidently wrong. NFW and Burkert fits: 25 to 30%.
- Also: choosing NFW or Burkert by Bayes factor (50 galaxies) is wrong 9 to 12% of the time.

**More numbers:**
- 500 test galaxies, the same ones for every method. On 2000 galaxies the coverage is 0.694 / 0.952.
- Slope RMSE: ours 0.30 (0.298), MCMC with a free slope (gNFW) 0.43 (0.432).
- Gaussian process baseline: coverage 0.53 / 0.90, RMSE 1.42.

**How to read it:**
- **Coverage** asks: how often does the true answer land inside the range? It should be 68% for the 68% range and 95% for the 95% range.
- **Too low** means the ranges are too narrow, so the method is overconfident (this is what MCMC does).
- **RMSE** is the typical size of the error, so lower is better.

### 4.2 Harder checks (the slide was removed; keep for questions)

An average can hide bad error bars, so we did three more checks:
1. **Classifier test (C2ST): 0.502.**
   - On 20,000 fake galaxies we built two piles: (our guess + data) and (true answer + data).
   - A classifier tried to tell the two piles apart. It scored 0.502, which is a coin flip, so it cannot.
   - Controls: a model made 30% overconfident is caught at 0.678; the null control scores 0.503.
2. **Different galaxies (5 / 5).**
   - We made 5 test sets unlike training: heavier stars, bigger halos, wrong error sizes, only cores, only cusps.
   - The model was never overconfident. The cusps-only set is too cautious (0.794 / 0.986), which is the safe direction.
3. **Unseen shape (DC14):** coverage 0.671 / 0.958, so the error bars stay honest.

### 4.3 Test 2: realistic galaxies, FIRE-2 (slide 13)

**Title:** Test 2: realistic galaxies (FIRE-2)

**Subtitle:** made by other scientists · gas and exploding stars included · true slope known · 3 galaxies × 100 observations

**Picture:** each thin line is one observation and the solid line is the true slope. The colours show the call: blue core, grey undecided, purple cusp.

| | Ours | NFW | Burkert |
|---|---|---|---|
| m10q (cusp) | ✓ never wrong | ✓ | ✗ 7 wrong |
| m11b (cusp) | ✓ never wrong | ✓ | ✗ 73 wrong |
| m11q (core) | ✓ finds core | ✗ 100 wrong | ✓ |

wrong = a confident call of the wrong type, out of 100

**Bottom line:** m11q: exploding stars turned a cusp (1.11) into a core (0.24). Our model finds it. NFW never does.

**Details:**
- m10q has a true slope of 0.99 and m11b of 1.05. Our model is mostly undecided on these because the data cannot tell, and that is honest.
- m11q has a true slope of 0.24 (1.11 in the same galaxy simulated without feedback). The truth is inside our 95% range in 100 of 100 observations, and we make 9 confident core calls, all correct.

### 4.4 Test 3: real galaxies, SPARC (slide 14)

**Title:** Test 3: 119 real galaxies (SPARC)

**Picture:** three horizontal bars on the same 119 galaxies:
- **Ours:** 11 core | 108 undecided
- **NFW fit:** 119 cusp
- **Burkert fit:** 92 core | 27 undecided

Caption: "NFW and Burkert: the formula picks the answer, not the data".

**Big number:** 11 / 0 / 108 (core / cusp / undecided)

- **Agrees with Hayashi 2026:** 0 opposite calls.
- **Mostly undecided:** too few points near the centre.
- **Main limit:** if the gas does not move in circles → all undecided.

**Why 119 of 175:**
- good-quality curves (quality 1 to 2)
- tilted 30° or more
- not flagged as unlike our training galaxies
- 34 galaxies were flagged by the posterior predictive check and 7 by inclination

**More numbers (for questions):**

| Method on the 119 | Core | Cusp | Undecided |
|---|---|---|---|
| Ours | 11 | 0 | 108 |
| Ours, M/L fixed | 17 | 2 | rest |
| Ours, sensitivity model (moving gas) | 0 | 0 | 119 |
| MCMC NFW | 0 | 119 | 0 |
| MCMC Burkert | 92 | 0 | 27 |
| MCMC gNFW (free slope) | 9 | 8 | 102 |
| Gaussian process | 0 | 10 | 109 |

- **Fixing M/L** gives more calls, but that confidence is false because the star weight is not really known.
- **Hayashi check:** there are 0 opposite calls, and 9 of our 11 cores are also cores in their work. Their slope is inside our 95% range for all 33 constrained galaxies.
- **Data sufficiency:**
  - A map built from simulations predicts how many SPARC galaxies should be decidable: 52. The actual number is 53.
  - P(core) by mass tercile is 0.63 / 0.57 / 0.85. This is suggestive only.

---

## 5. Conclusion and limits (slide 16)

**What we showed:**
1. **No formula picked first:** the shape comes from the data.
2. **Honest error bars:** 70 / 95 on target · old method 55 / 77.
3. **Never confidently wrong:** fixed formulas are confidently wrong 25 to 30% of the time.
4. **Real galaxies:** 11 core · 0 cusp · 108 undecided.

**Limits:**
- **Gas in circles:** if the gas moves otherwise, everything becomes undecided.
  - Under non-circular motions the coverage drops to 0.574 / 0.855.
  - None of the 11 core calls survives the sensitivity model.
- **Simulator:** the model is only as good as the fake galaxies.
- **Poor fits:** 34 of 175 real galaxies were flagged.

**Bottom line:** Most real galaxies cannot decide yet. The ones that can are cores.

---

## 6. Live demo app

**Link:** https://cusp-or-core.streamlit.app/. It runs the real 3-seed model.

**Run it locally:** `.venv\Scripts\streamlit run app\app.py`

The demo slide (15) shows an app sketch and these texts:
- **Try it live:**
  1. Pick a SPARC galaxy, or build one.
  2. Run the real 3-seed model.
  3. See 1000 guesses → core, cusp or undecided.
- **Open and repeatable:**
  - all the code is public on GitHub
  - one command rebuilds every table on a normal CPU
  - the rules were written before the results
- If asked: 84 automated tests check the code, and the test galaxies were never used to choose the model.
- **Demo tip:** DDO 154 sits on the edge (P(core) about 0.95), so it may show core or undecided. Both are fine.

### 6.1 App layout, top to bottom

**Sidebar:**
- Choose a real SPARC galaxy, or build a simulated one with sliders.
- The simulated option can show the true halo.

**Hero:**
- Title in sage.
- Line: "Pick a galaxy on the left and follow the four steps."

**Four result cards in a row:**
- **answer:** CORE / CUSP / UNDECIDED
- **chance of core:** percent of guesses below 0.5, rounded down so that 94.8% never shows as 95%
- **chance of cusp:** percent above 0.8
- **slope at 0.5 kpc:** median with a range

**Step 1, "What we measure"** (left column): the rotation curve.
- Observed points with error bars (white).
- Gas (dotted) and stars (disk; bulge dash-dot) in muted white.
- The model's fitted curve in sage.

**Step 2, "What the model guesses"** (right column): a histogram of the 1000 slope guesses.
- Core zone and cusp zone shaded; y axis "number of guesses".
- "core" label on the left, "cusp" label on the right.
- NFW (lavender) and Burkert (white) fits are shown as spikes for comparison.

**Step 3, "The dark matter it found":** density profile and slope profile against radius, with the model's band, plus the truth for simulated galaxies.

**Step 4, "See the shape":** four 3D height maps.
- Height = log density from 2 kpc in to the centre.
- Order, left to right: **typical cusp** ("a spike", lavender) · **typical core** ("a flat top", blue) · **steepest likely** · **flattest likely**.
- The last two are this galaxy's 95th and 5th percentile shapes. They are coloured by kind: blue = core-like, lavender = cusp-like, sage = in between.
- A white ring marks 0.5 kpc. The label "this galaxy: CALL" sits above the right two panels.
- Text: "Height = how much dark matter there is, from 2 kpc in to the centre. A cusp rises into a sharp spike; a core levels off into a flat top. On the right are this galaxy's steepest and flattest likely shapes (95% of the guesses lie between them). The white ring is 0.5 kpc, where the call is made. Drag to rotate."
- Verdict sentence underneath. For example: "Both likely shapes are core-like, so the model is sure: CORE." If the two shapes differ, it explains why the answer is undecided.

**Explore the halo in 3D:**
- A cloud of 8000 dots for this galaxy's dark matter halo, out to 2 kpc. Denser regions have more dots.
- Checkboxes:
  - **highlight the centre** (on): dots inside 0.5 kpc are sage, the rest lavender
  - **show where we measured** (off): dotted rings at the measured radii
  - **show the true halo next to it** (simulated galaxies only)
- Title: "X% of dots in the centre". A cusp packs more dots into the centre.

**Why not just fit a formula?** Three cards:
- **our model:** shape from data, can say undecided
- **NFW:** always a cusp
- **Burkert:** mostly a core

**Expanders:** "Try this" (suggested galaxies and sliders) and "Limits of this model".

---

## 7. Design system (slides and app)

**Colours.** Use only these five plus white. No gradients.

| Hex | Name | Use |
|---|---|---|
| #23201B | dark | background |
| #3F2646 | plum | undecided bars, quiet fills |
| #34369B | blue | core |
| #7C67A0 | lavender | cusp, number circles |
| #C8C693 | sage | headings, model line, accents |
| #FFFFFF | white | body text (soft, about 0.85 opacity), observed data |

**Colour meaning stays fixed everywhere:**
- core = blue
- cusp = lavender
- undecided = plum, or sage at low opacity (#c8c69359 on the SPARC slide)
- our model = sage
- data = white

**Fonts:** Space Grotesk for headings, Inter for body.

**Style rules:**
- Dark theme, 16:9 slides.
- Keyword text, not sentences; one message per slide.
- Lists use numbered circles (lavender) or simple dots.
- No rounded or boxy "AI-looking" cards, and no coloured boxes behind text. Separate cards with only a thin top border.
- Headings in sage; body in soft white.
- Few contrasting colours on one screen.
- Charts: no chart junk, direct labels instead of legends where possible, and the same colour meaning on every chart.
- No em dashes in any text.

**Cover / thank-you motif:** a simple SVG spiral galaxy on dark.

**Cover text:**
- Title: "Cusp or Core"
- Subtitle: the full project title
- Names
- "CS 405 Deep Learning · NUST SEECS"

**Thank-you text:**
- "Thank you", then "Questions?"
- Demo and Code links
- Names and course

---

## 8. Glossary (simple words)

- **Dark matter:** invisible mass we detect only by its pull.
- **Rotation curve:** speed of stars and gas against distance from the centre.
- **Halo:** the big ball of dark matter around a galaxy.
- **Cusp / core:** dark matter density that keeps rising into the centre (cusp) or goes flat (core).
- **Slope (gamma):** how fast density rises toward the centre. 0 = flat, 1 = NFW cusp.
- **kpc:** kiloparsec, about 3,260 light years.
- **NFW:** the cusp formula from dark-matter-only simulations.
- **Burkert:** a cored formula.
- **gNFW:** NFW with a free inner slope.
- **Einasto, pseudo-isothermal, coreNFW, DC14:** other halo formulas. DC14 was held out for testing.
- **M/L:** mass-to-light ratio, which turns starlight into star mass.
- **Inclination / tilt:** the angle we view the disk from. It is needed to turn measured speed into true speed.
- **Posterior:** all answers that fit the data, with how likely each one is. Our 1000 guesses are samples from it.
- **NPE:** neural posterior estimation. A network learns the posterior from simulations.
- **Set transformer:** a network that uses attention to read a set of points of any size and any order.
- **Attention:** each point looks at every other point to decide what matters.
- **Flow matching:** a generative model that learns how to move random noise into realistic guesses, step by step.
- **NSF, RealNVP, MDN:** other ways to produce guesses (spline flow, RealNVP flow, mixture of Gaussians). We compared them.
- **Ensemble / seeds:** 3 copies trained from different random starts, with their guesses pooled.
- **MCMC:** the classic slow way to get a posterior for one fitted formula (minutes per galaxy).
- **Bayes factor:** the classic way to choose between two formulas.
- **Gaussian process (GP):** a flexible curve-fitting baseline.
- **68% / 95% range:** the middle 68% or 95% of the guesses. This is the Bayesian version of an error bar (a credible interval).
- **Coverage / calibration:** how often the truth lands in the range. Honest means 68% and 95%.
- **Overconfident:** the ranges are too narrow, so coverage is below target.
- **RMSE:** root mean square error. Square the errors, average them, take the root. It is the typical size of a miss.
- **AUC:** how well a score separates cusps from cores. 1 is perfect, 0.5 is guessing.
- **C2ST:** classifier two-sample test. If a classifier cannot tell our guesses from the truth (0.5), the posterior is right.
- **Posterior predictive check:** do the curves made from our guesses look like the data? If not, the galaxy is flagged.
- **Sensitivity model:** a copy of the model trained with non-circular gas motions, used to test our main limit.
- **FIRE-2:** realistic galaxy simulations with gas and supernova feedback, made by other scientists.
- **SPARC:** a catalogue of 175 real rotation curves (Lelli, McGaugh, Schombert 2016).
- **Feedback:** energy from exploding stars that can push dark matter out of the centre.

---

## 9. Likely viva questions, short answers

1. **Why deep learning and not just MCMC?**
   - MCMC needs one formula and takes minutes per galaxy. Its error bars were too narrow on our tests (0.55 / 0.77).
   - Our network gives the full posterior in about 40 ms, with a flexible shape and honest error bars.
2. **Why a set transformer?**
   - Galaxies have 4 to 120 points in any order, and attention sees all the points together.
   - We compared MLP, CNN, DeepSet and the set transformer, and the set transformer plus flow matching won by our pre-written rule.
3. **What is flow matching?**
   - It learns a velocity field that moves Gaussian noise to the posterior.
   - At test time we push 1000 noise samples through it (50 RK4 steps) and get 1000 guesses.
4. **Is the 64-number summary the noise?** No. The 64 numbers summarise the galaxy. The noise is separate: it is the starting point that flow matching reshapes, conditioned on those 64 numbers.
5. **What are the 13 numbers?** 8 slope points, the density at 1 kpc, disk M/L, bulge M/L, distance and tilt.
6. **How do you know the error bars are honest?**
   - Coverage on simulated galaxies is 0.70 / 0.95.
   - The C2ST scores 0.502.
   - Coverage holds under 5 prior shifts, on the unseen DC14 shape, and on FIRE-2.
7. **Why 0.5 and 0.8, and why 95%?**
   - The lines sit between textbook cores (at most 0.32) and textbook cusps (at least 1.05).
   - 95% keeps wrong calls rare.
   - All of these were fixed before the results.
8. **Why so many undecided?** Most real galaxies have too few points near the centre. Our data-sufficiency map predicted 52 decidable galaxies and we got 53.
9. **Did you train on real galaxies?** No. We trained only on simulations; SPARC and FIRE-2 are used for testing only.
10. **What is the biggest weakness?**
    - We assume the gas moves in circles. With non-circular motions all 119 galaxies become undecided, so our 11 cores depend on this assumption.
    - We state it openly. It matches Dado, Oman et al. 2026.
11. **Why not fix M/L?** It gives 17 cores and 2 cusps, but that confidence is false because M/L is not known.
12. **What is new compared to the papers?** We are the only work that fills all four gaps at once:
    - a flexible shape
    - all the uncertainties in the error bar
    - the ability to say undecided
    - error bars that are tested
13. **Is it reproducible?** Yes. The code is public, one command rebuilds every table on a CPU, 84 automated tests check the code, and the selection rules were written before the results.

---

## 10. Key numbers cheat sheet

| What | Number |
|---|---|
| Fake training galaxies | 500,000 |
| Parameters per guess | 13 |
| Guesses per galaxy | 1000 (about 1002 from 3 seeds) |
| Model size | 0.86 M parameters |
| Time per galaxy | about 40 ms |
| Coverage (ours / MCMC gNFW / GP) | 0.70/0.95 · 0.55/0.77 · 0.53/0.90 |
| Slope RMSE (ours / gNFW / GP) | 0.30 · 0.43 · 1.42 |
| Confidently wrong (ours / NFW and Burkert / Bayes factor) | 0% · 25 to 30% · 9 to 12% |
| C2ST (ours / 30% overconfident control / null) | 0.502 · 0.678 · 0.503 |
| DC14 coverage | 0.671 / 0.958 |
| Coverage under moving gas | 0.574 / 0.855 |
| FIRE-2 m11q | true slope 0.24 (1.11 without feedback); inside our 95% range 100/100; NFW wrong 100/100 |
| SPARC | 175 → 119; 11 core / 0 cusp / 108 undecided |
| Hayashi 2026 | 0 opposite calls |
