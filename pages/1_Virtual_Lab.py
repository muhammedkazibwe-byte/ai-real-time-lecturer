import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

import auth
import theme

theme.setup_page("Virtual Lab | Nua Scholar")

# The labs folder sits next to app.py (one level above this pages/ folder)
LABS_DIR = Path(__file__).resolve().parent.parent / "labs"

SEC = {"secondary", "university"}
UNI = {"university"}

LABS = {
    "Biology: Food Tests & Osmosis": {
        "file": "biology.html", "height": 1900, "levels": SEC,
        "aim": "Identify nutrients with food tests and find the isotonic point of potato tissue.",
        "skills": "Benedict's, iodine and biuret tests, water bath safety, osmosis, graph reading.",
    },
    "Chemistry: Titration": {
        "file": "titration.html", "height": 1750, "levels": SEC,
        "aim": "Find the unknown concentration of an acid by titrating it against standard NaOH.",
        "skills": "Burette reading, rough and accurate titres, concordant results, mole calculations.",
    },
    "Physics: Electric Circuits": {
        "file": "circuits.html", "height": 1500, "levels": SEC,
        "aim": "Measure current and voltage, discover Ohm's law, and compare series and parallel circuits.",
        "skills": "Ammeter and voltmeter use, V-I graphs, gradient as resistance, total resistance.",
    },
    "Physics: Pendulum (find g)": {
        "file": "pendulum.html", "height": 1750, "levels": SEC,
        "aim": "Plan an investigation, time a pendulum and find g from a T-squared against L graph.",
        "skills": "Variables, timing 20 oscillations, results tables, graph gradient, reducing errors.",
    },
    "Physics: Hooke's Law (spring constant)": {
        "file": "hooke.html", "height": 1900, "levels": SEC,
        "aim": "Load a spring, plot extension against force, and find the spring constant and elastic limit.",
        "skills": "Reading a rule, force and extension, straight-line graphs, gradient, elastic limit.",
    },
    "Physics: Principle of Moments (unknown mass)": {
        "file": "moments.html", "height": 1500, "levels": SEC,
        "aim": "Balance a metre rule on a knife edge to find the mass of an unknown parcel.",
        "skills": "Moments, balancing, distances from the pivot, averaging repeated results.",
    },
    "Physics: Density and Upthrust (guided)": {
        "file": "density.html", "height": 1500, "levels": SEC,
        "aim": "Find the density of metal blocks by weighing them in air and in water.",
        "skills": "Newton meter reading, upthrust, relative density, repeating with other materials.",
    },
    "Physics: Reflection of Light (guided)": {
        "file": "reflection.html", "height": 1500, "levels": SEC,
        "aim": "Show that the angle of incidence equals the angle of reflection at a plane mirror.",
        "skills": "The normal, measuring angles correctly, repeating readings, straight-line graph.",
    },
    "Dry Lab: Physics (3D open bench)": {
        "file": "dry_physics.html", "height": 2400, "levels": SEC,
        "aim": "Meet every O-level physics practical instrument on a 3D bench: rules, vernier, micrometer, balances, springs, lenses, meters, thermometers, ripple tank and more.",
        "skills": "Reading scales, zero error, parallax, series and parallel meters, ray tracing, heat and wave apparatus, noting readings.",
    },
    "Chemistry: Rates of Reaction (guided)": {
        "file": "rates.html", "height": 1500, "levels": SEC,
        "aim": "Show how the concentration of a solution changes the speed of a reaction (disappearing cross).",
        "skills": "Fair testing, timing, rate = 1 / time, straight-line graph, collision theory.",
    },
    "Chemistry: Heat of Neutralisation (guided)": {
        "file": "enthalpy.html", "height": 1700, "levels": SEC,
        "aim": "Measure the temperature rise when acid meets alkali and calculate the enthalpy change.",
        "skills": "Calorimetry, Q = mcΔT, moles, exothermic reactions, sources of error.",
    },
    "Chemistry: Qualitative Analysis of Salts (guided)": {
        "file": "qualitative.html", "height": 1800, "levels": SEC,
        "aim": "Identify the positive and negative ions in unknown salts using NaOH, ammonia, barium nitrate and silver nitrate.",
        "skills": "Precipitates, excess reagent, anion tests, writing test, observation and conclusion.",
    },
    "Chemistry: Reactivity Series of Metals (guided)": {
        "file": "reactivity.html", "height": 1500, "levels": SEC,
        "aim": "Rank magnesium, zinc, iron and copper using dilute acid and displacement from copper(II) sulphate.",
        "skills": "Fair testing, observing gas and displacement, building the reactivity series.",
    },
    "Dry Lab: Chemistry (3D open bench)": {
        "file": "dry_chemistry.html", "height": 1150, "levels": SEC,
        "aim": "Choose your own apparatus and reagents on a 3D bench and test what happens when you mix, heat and observe.",
        "skills": "Precipitate tests, acid and metal reactions, neutralisation heat, indicators, careful observation.",
    },
    "Dry Lab: Biology (3D open bench)": {
        "file": "dry_biology.html", "height": 1150, "levels": SEC,
        "aim": "Choose your own apparatus and samples on a 3D bench: food tests, enzymes and osmosis.",
        "skills": "Benedict's, iodine, biuret and ethanol tests, enzyme temperature effects, osmosis in potato.",
    },
    "Biology: Frog and Rat Dissection (3D)": {
        "file": "dissection.html", "height": 1100, "levels": SEC,
        "aim": "Dissect a frog or a rat on screen, layer by layer, and identify each organ and its job.",
        "skills": "Pinning, incision, opening the body wall, organ positions and functions, comparing two animals.",
    },
    "Biology: Enzyme Activity (guided)": {
        "file": "enzymes.html", "height": 1700, "levels": SEC,
        "aim": "Show how temperature and pH change the rate of catalase breaking down hydrogen peroxide.",
        "skills": "Fair testing, collecting gas, optimum temperature and pH, denaturation, graph reading.",
    },
    "Biology: Soil Experiments (guided)": {
        "file": "soil.html", "height": 1700, "levels": SEC,
        "aim": "Compare sandy soil, loam and clay for drainage, water retention, capillarity, composition and pH.",
        "skills": "Drainage and retention, capillary rise, air, water and humus content, choosing soil for crops.",
    },
    "Biology: Anatomy and Classification of Specimens (guided)": {
        "file": "specimens.html", "height": 1500, "levels": SEC,
        "aim": "Observe, label and classify a leaf, flower, grasshopper and tilapia, and state their adaptations.",
        "skills": "Observation, labelled biological drawing, adaptations, classification, magnification.",
    },
    "A-level Chemistry: Titration of Iron(II) with Manganate(VII) (guided)": {
        "file": "redox.html", "height": 1500, "levels": SEC,
        "aim": "Find the percentage purity of iron(II) sulphate by redox titration with potassium manganate(VII).",
        "skills": "Redox ratios, rough and accurate titres, concordant results, mole calculations, percentage purity.",
    },
    "A-level Chemistry: Qualitative Analysis of a Salt Mixture (guided)": {
        "file": "qualitative_mix.html", "height": 1900, "levels": SEC,
        "aim": "Identify two cations and two anions in a mixture, including transition metal ions.",
        "skills": "Precipitates and excess reagent, sodium carbonate extract, anion tests, test-observation-inference.",
    },
    "A-level Chemistry: Organic Qualitative Analysis (guided)": {
        "file": "qualitative_organic.html", "height": 1900, "levels": SEC,
        "aim": "Identify the functional group of an unknown organic compound with bench tests.",
        "skills": "2,4-DNPH, Tollens', Fehling's, FeCl3, bromine water, sodium carbonate, dichromate.",
    },
    "A-level Chemistry: Double Indicator Titration (guided)": {
        "file": "double_indicator.html", "height": 1500, "levels": SEC,
        "aim": "Find the concentrations of NaOH and Na2CO3 in a mixture using phenolphthalein and methyl orange.",
        "skills": "Two end-points, V1 and V2, stage reactions, mole calculations.",
    },
    "A-level Chemistry: Iodometric Titration of Copper(II) (guided)": {
        "file": "iodometry.html", "height": 1500, "levels": SEC,
        "aim": "Find the percentage purity of copper(II) sulphate using iodine and sodium thiosulphate.",
        "skills": "Iodine-thiosulphate titration, starch end-point, ratio chains, percentage purity.",
    },
    "A-level Chemistry: Clock Reaction and Rate Law (guided)": {
        "file": "clock.html", "height": 1800, "levels": SEC,
        "aim": "Find the orders of reaction for persulphate and iodide and write the rate law.",
        "skills": "Rate from 1/t, changing one variable, order of reaction, rate law.",
    },
    "A-level Chemistry: Enthalpy of Solution and Precipitation (guided)": {
        "file": "enthalpy_solution.html", "height": 1500, "levels": SEC,
        "aim": "Find the enthalpy of solution of ammonium nitrate by calorimetry.",
        "skills": "Q = mcdT, temperature-time graph, extrapolation, sign of enthalpy change.",
    },
    "Physics: Focal Length of a Converging Lens (optical bench)": {
        "file": "optics_lens.html", "height": 1750, "levels": SEC,
        "aim": "Set up a lamp, lens and screen on an optical bench and find the focal length of the lens.",
        "skills": "Object and image distances, lens formula, 1/v against 1/u graph, sharp image judgement.",
    },
    "Physics: Focal Length of a Concave Mirror (optical bench)": {
        "file": "optics_mirror.html", "height": 1500, "levels": SEC,
        "aim": "Use an illuminated object to find the radius of curvature and focal length of a concave mirror.",
        "skills": "Centre of curvature, R = 2f, judging a sharp image, repeat readings.",
    },
    "Physics: Refraction, Critical Angle and Prism": {
        "file": "refraction.html", "height": 2100, "levels": SEC,
        "aim": "Find the refractive index of glass from a block, a semicircular block and a prism.",
        "skills": "Snell's law, sin i against sin r, critical angle, total internal reflection, minimum deviation.",
    },
    "Physics: Internal Resistance of a Dry Cell": {
        "file": "internal_resistance.html", "height": 2000, "levels": SEC,
        "aim": "Measure the e.m.f. and internal resistance of a dry cell with an ammeter, voltmeter and rheostat.",
        "skills": "Series and parallel meters, V = E - Ir, gradient and intercept, lost volts.",
    },
    "Physics: Resistance per Unit Length of a Wire (metre bridge)": {
        "file": "metre_bridge.html", "height": 1900, "levels": SEC,
        "aim": "Use a metre bridge to find the resistance of wires of different lengths and the resistance per unit length.",
        "skills": "Balance point, X = R(100 - l)/l, proportionality, straight line through the origin.",
    },
    "Chemistry: Electrolysis (guided)": {
        "file": "electrolysis.html", "height": 2200, "levels": SEC,
        "aim": "Electrolyse dilute acid, copper(II) sulphate and brine, and decide what is made at each electrode.",
        "skills": "Anode and cathode, gas tests, copper refining and plating, discharge rules.",
    },
    "Biochemistry: Protein Assay & Enzyme Kinetics": {
        "file": "biochemistry.html", "height": 2000, "levels": UNI,
        "aim": "Build a standard curve, measure an unknown protein, and find Km and Vmax.",
        "skills": "Micropipetting, spectrophotometry, Beer-Lambert law, Michaelis-Menten plots.",
    },
    "Physiology: Muscle, Blood Pressure & Spirometry": {
        "file": "physiology.html", "height": 2000, "levels": UNI,
        "aim": "Record muscle twitches and tetanus, measure blood pressure, and read lung volumes.",
        "skills": "Stimulators and kymographs, sphygmomanometry, spirometry, interpreting traces.",
    },
    "Microbiology: Streaking, Gram Stain & Sensitivity": {
        "file": "microbiology.html", "height": 2000, "levels": UNI,
        "aim": "Use aseptic technique, Gram stain and identify bacteria, and test antibiotic sensitivity.",
        "skills": "Flame sterilisation, streak plates, microscopy, Kirby-Bauer zone measurement.",
    },
}

HEAD = '<div class="ns-eyebrow">Practical sciences</div>'
SUB = (
    '<p class="ns-sub">Practise science practicals on screen before you try them for real. '
    "Mistakes here cost nothing.</p>"
)

user = auth.current_user()
if not user:
    st.markdown(HEAD, unsafe_allow_html=True)
    st.title("Virtual Lab")
    st.warning("Please log in first.", icon=":material/login:")
    try:
        st.page_link("app.py", label="Go to the login page", icon=":material/login:")
    except Exception:
        st.write("Open the main page (first link in the left menu) to log in.")
    st.stop()

auth.sidebar_account(user)

st.markdown(HEAD, unsafe_allow_html=True)
st.title("Virtual Lab")

if not auth.can_use_lab(user):
    st.info(
        "The Virtual Lab is for **secondary and university** students. "
        "Keep learning with your AI lecturer on the main page, and the lab will "
        "unlock when you move up.",
        icon=":material/lock:",
    )
    try:
        st.page_link("app.py", label="Back to my lecturer", icon=":material/school:")
    except Exception:
        pass
    st.stop()

st.markdown(SUB, unsafe_allow_html=True)

available = {
    name: lab for name, lab in LABS.items()
    if user["level"] in lab["levels"] and (LABS_DIR / lab["file"]).exists()
}
if not available:
    st.info("No labs are available for your level yet. Please check back soon.")
    st.stop()
if user["level"] == "university" and any(
    not (LABS_DIR / l["file"]).exists() for l in LABS.values() if user["level"] in l["levels"]
):
    st.caption("More university labs are on the way.")

choice = st.selectbox("Choose an experiment", list(available.keys()))
lab = available[choice]

col1, col2 = st.columns(2)
col1.info(f"**Aim:** {lab['aim']}", icon=":material/target:")
col2.info(f"**Skills practised:** {lab['skills']}", icon=":material/build:")

lab_path = LABS_DIR / lab["file"]
if lab_path.exists():
    lab_html = lab_path.read_text(encoding="utf-8")
    if hasattr(st, "iframe"):  # newer Streamlit versions
        st.iframe(lab_html, height=lab["height"])
    else:
        components.html(lab_html, height=lab["height"], scrolling=True)
else:
    st.error(
        f"Lab file not found: labs/{lab['file']}. "
        "Make sure the labs folder is uploaded next to app.py in your GitHub repo."
    )

st.divider()
with st.expander(":material/lightbulb: Ask the Professor about this experiment"):
    st.write(
        "Go back to **AI Lecturer** (top of the left menu), then ask the Professor in the Lecture Chat, "
        f"for example: *Explain the theory behind the {choice.split(':')[1].strip()} experiment "
        "and the common mistakes students make.*"
    )

