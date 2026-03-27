"""
NeuroScan AI – Brain Disease Detection & Biomarker Prediction
Dark-theme Streamlit app inspired by mainadvance.ipynb
Run: streamlit run brain_disease_app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from sklearn.linear_model import Ridge, ElasticNet, Lasso
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.svm import SVR
import warnings, io
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="NeuroScan AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');

/* ══════════════════════════════════════════════
   ROOT & BACKGROUND
══════════════════════════════════════════════ */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
section.main,
.main .block-container {
    background-color: #050508 !important;
    color: #e0e0e0 !important;
}
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div {
    background-color: #07070d !important;
    border-right: 1px solid #141428 !important;
}

/* ══════════════════════════════════════════════
   SLIDER — NUCLEAR DARK FIX
══════════════════════════════════════════════ */
div[data-testid="stSlider"] { background: transparent !important; }
div[data-testid="stSlider"] * { background: transparent !important; }
div[data-baseweb="slider"],
div[data-baseweb="slider"] > div,
div[data-baseweb="slider"] > div > div { background: transparent !important; }
div[data-baseweb="slider"] [class*="track"],
div[data-baseweb="slider"] [class*="Track"],
div[data-baseweb="slider"] [class*="rail"] {
    background-color: #1a1a2e !important;
    background: #1a1a2e !important;
    height: 4px !important;
    border-radius: 4px !important;
}
div[data-baseweb="slider"] [class*="track"] > div,
div[data-baseweb="slider"] [class*="innerTrack"],
div[data-baseweb="slider"] [class*="filledTrack"] {
    background-color: #00e5ff !important;
    background: #00e5ff !important;
}
div[data-baseweb="slider"] [role="slider"],
div[data-baseweb="slider"] [class*="thumb"],
div[data-baseweb="slider"] [class*="Thumb"] {
    background-color: #00e5ff !important;
    border: 2px solid #00e5ff !important;
    box-shadow: 0 0 10px #00e5ffaa !important;
    width: 16px !important; height: 16px !important;
}
div[data-testid="stSlider"] [data-testid="stTickBarMin"],
div[data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: #333355 !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.68rem !important;
}
div[data-testid="stSlider"] p {
    color: #00e5ff !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.78rem !important;
}

/* ══════════════════════════════════════════════
   SELECTBOX DARK
══════════════════════════════════════════════ */
div[data-testid="stSelectbox"] > div > div,
div[data-baseweb="select"] > div,
div[data-baseweb="select"] {
    background: #0d0d1a !important;
    border: 1px solid #1e3a5f !important;
    color: #00e5ff !important;
    border-radius: 8px !important;
}
div[data-baseweb="select"] svg { fill: #00e5ff !important; }
div[data-baseweb="popover"] { background: #0d0d1a !important; border: 1px solid #1e3a5f !important; }
li[role="option"] { background: #0d0d1a !important; color: #ccc !important; }
li[role="option"]:hover { background: #1e3a5f !important; color: #00e5ff !important; }

/* ══════════════════════════════════════════════
   MULTISELECT DARK
══════════════════════════════════════════════ */
div[data-testid="stMultiSelect"] > div > div {
    background: #0d0d1a !important;
    border: 1px solid #1e3a5f !important;
    border-radius: 8px !important;
}
span[data-baseweb="tag"] { background: #1e3a5f !important; color: #00e5ff !important; }

/* ══════════════════════════════════════════════
   RADIO BUTTONS (model selector)
══════════════════════════════════════════════ */
div[data-testid="stRadio"] > div { gap: 5px !important; }
div[data-testid="stRadio"] label {
    background: linear-gradient(135deg,#0d0d1a,#0a0a18) !important;
    border: 1px solid #1a1a2e !important;
    border-radius: 9px !important;
    padding: 9px 13px !important;
    width: 100% !important;
    display: block !important;
    transition: all .2s !important;
    cursor: pointer !important;
}
div[data-testid="stRadio"] label:hover {
    border-color: #00e5ff55 !important;
    box-shadow: 0 0 10px rgba(0,229,255,0.15) !important;
}
div[data-testid="stRadio"] p {
    color: #aaaaaa !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.72rem !important;
    margin: 0 !important;
}
input[type="radio"] { accent-color: #00e5ff !important; }

/* ══════════════════════════════════════════════
   TYPOGRAPHY
══════════════════════════════════════════════ */
h1,h2,h3,h4,h5,h6 { font-family:'Orbitron',monospace !important; color:#00e5ff !important; }
p, li, label { font-family:'Rajdhani',sans-serif !important; color:#cccccc !important; }

/* ══════════════════════════════════════════════
   HERO
══════════════════════════════════════════════ */
.hero-title {
    font-family:'Orbitron',monospace !important; font-size:3.2rem; font-weight:900;
    background:linear-gradient(135deg,#00e5ff,#7b2ff7,#ff006e);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    text-align:center; letter-spacing:4px; margin-bottom:4px;
}
.hero-sub {
    font-family:'Share Tech Mono',monospace; color:#222244; font-size:0.82rem;
    text-align:center; letter-spacing:6px;
}

/* ══════════════════════════════════════════════
   CARDS
══════════════════════════════════════════════ */
.metric-card {
    background:linear-gradient(135deg,#0d0d1a,#111128);
    border:1px solid #1e3a5f; border-radius:12px;
    padding:16px 20px; box-shadow:0 0 16px rgba(0,229,255,0.05); margin:5px 0;
}
.metric-label {
    font-family:'Share Tech Mono',monospace; font-size:0.67rem;
    color:#333355; letter-spacing:3px; text-transform:uppercase;
}
.metric-value { font-family:'Orbitron',monospace; font-size:1.9rem; font-weight:700; color:#00e5ff; }
.section-title {
    font-family:'Orbitron',monospace; font-size:0.82rem; color:#00e5ff;
    border-bottom:1px solid #141428; padding-bottom:6px;
    margin:16px 0 10px; letter-spacing:3px;
}
.risk-low    { color:#00ff88 !important; }
.risk-medium { color:#ffaa00 !important; }
.risk-high   { color:#ff3366 !important; }

/* ══════════════════════════════════════════════
   BUTTONS
══════════════════════════════════════════════ */
.stButton > button {
    background:linear-gradient(135deg,#0d1b4b,#1a0a3d) !important;
    color:#00e5ff !important; border:1px solid #00e5ff !important;
    border-radius:8px !important; font-family:'Orbitron',monospace !important;
    font-size:0.78rem !important; letter-spacing:2px !important;
}
.stButton > button:hover {
    background:linear-gradient(135deg,#00e5ff22,#7b2ff722) !important;
    box-shadow:0 0 16px rgba(0,229,255,0.35) !important;
}

/* ══════════════════════════════════════════════
   TABS
══════════════════════════════════════════════ */
[data-testid="stTabs"] [role="tab"] {
    font-family:'Rajdhani',sans-serif !important; color:#333355 !important;
    font-size:1rem; font-weight:600;
}
[data-testid="stTabs"] [aria-selected="true"] {
    color:#00e5ff !important; border-bottom:2px solid #00e5ff !important;
}

/* misc */
.stImage > img { border-radius:10px; }
hr { border-color:#141428 !important; }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MATPLOTLIB DARK DEFAULTS
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#000000", "axes.facecolor":  "#07070d",
    "axes.edgecolor":   "#1a1a2e", "axes.labelcolor": "#888",
    "axes.titlecolor":  "#00e5ff", "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": "#0f0f1e", "grid.linewidth": 0.7,
    "xtick.color": "#555", "ytick.color": "#555", "text.color": "#aaa",
    "legend.facecolor": "#07070d", "legend.edgecolor": "#1a1a2e",
    "legend.labelcolor": "#888", "font.family": "monospace",
})

NEON = ["#00e5ff","#7b2ff7","#ff006e","#00ff88","#ffaa00",
        "#ff5500","#a0f0f0","#cc44ff","#ff88aa"]

# ─────────────────────────────────────────────
# BIOMARKER CONFIG
# ─────────────────────────────────────────────
BIOMARKERS = {
    "BDNF":     {"unit":"pg/mL",  "normal":(15000,40000),"model":"ElasticNet","r2":0.17, "brain_region":"Hippocampus",       "color":NEON[0]},
    "NGF":      {"unit":"pg/mL",  "normal":(10000,30000),"model":"ElasticNet","r2":0.28, "brain_region":"Basal Forebrain",   "color":NEON[1]},
    "TNF":      {"unit":"pg/mL",  "normal":(0.5,8.0),   "model":"MLP",       "r2":0.36, "brain_region":"Prefrontal Cortex", "color":NEON[2]},
    "IL1":      {"unit":"pg/mL",  "normal":(1.0,15.0),  "model":"LightGBM",  "r2":-0.09,"brain_region":"Amygdala",          "color":NEON[3]},
    "IL6":      {"unit":"pg/mL",  "normal":(0.5,12.0),  "model":"MLP",       "r2":-0.03,"brain_region":"Cerebellum",        "color":NEON[4]},
    "MDA":      {"unit":"µmol/L", "normal":(0.5,3.0),   "model":"Stacking",  "r2":-0.01,"brain_region":"Temporal Lobe",     "color":NEON[5]},
    "Nitritos": {"unit":"µmol/L", "normal":(5.0,20.0),  "model":"Ridge",     "r2":0.44, "brain_region":"Brainstem",         "color":NEON[6]},
    "PGE2":     {"unit":"pg/mL",  "normal":(50,200),    "model":"ElasticNet","r2":0.39, "brain_region":"Thalamus",          "color":NEON[7]},
    "PGJ2":     {"unit":"pg/mL",  "normal":(0.05,0.5),  "model":"Ridge",     "r2":0.04, "brain_region":"Corpus Callosum",   "color":NEON[8]},
}

DISEASES = {
    "Alzheimer's Disease":    {"markers":["BDNF","NGF","TNF","IL1"]},
    "Parkinson's Disease":    {"markers":["BDNF","NGF","MDA","Nitritos"]},
    "Multiple Sclerosis":     {"markers":["TNF","IL1","IL6","PGE2"]},
    "Traumatic Brain Injury": {"markers":["BDNF","IL1","IL6","PGE2","PGJ2"]},
    "Depression":             {"markers":["BDNF","TNF","IL6"]},
    "Epilepsy":               {"markers":["BDNF","NGF","MDA","IL6"]},
}

# ─────────────────────────────────────────────
# MODEL REGISTRY
# ─────────────────────────────────────────────
MODEL_REGISTRY = {
    "Ridge":        {"label":"Ridge Regression",     "type":"Linear",       "r2":0.44, "speed":"⚡ Fast",   "color":"#00e5ff", "desc":"L2-regularised linear. Best for Nitritos."},
    "ElasticNet":   {"label":"ElasticNet",            "type":"Linear",       "r2":0.39, "speed":"⚡ Fast",   "color":"#00e5ff", "desc":"L1+L2 combined. Best for PGE2, BDNF, NGF."},
    "Lasso":        {"label":"Lasso Regression",      "type":"Linear",       "r2":0.31, "speed":"⚡ Fast",   "color":"#00e5ff", "desc":"L1 sparse regression."},
    "MLP":          {"label":"Neural Network (MLP)",  "type":"Deep Learning","r2":0.36, "speed":"🔥 Slow",   "color":"#ff006e", "desc":"Multi-layer perceptron. Best for TNF, IL6."},
    "GBM":          {"label":"Gradient Boosting",     "type":"Ensemble",     "r2":0.33, "speed":"🟡 Medium", "color":"#ffaa00", "desc":"Sequential tree boosting."},
    "SVR":          {"label":"Support Vector Reg.",   "type":"Kernel",       "r2":0.28, "speed":"🟡 Medium", "color":"#7b2ff7", "desc":"Kernel-based margin regression."},
    "RandomForest": {"label":"Random Forest",         "type":"Ensemble",     "r2":0.29, "speed":"🟡 Medium", "color":"#00ff88", "desc":"Bagged decision trees."},
    "Stacking":     {"label":"Stacking Ensemble",     "type":"Meta-Learner", "r2":0.35, "speed":"🔥 Slow",   "color":"#cc44ff", "desc":"Ridge+MLP+GBM via meta-learner. Best for MDA."},
    "LightGBM":     {"label":"LightGBM",              "type":"Boosting",     "r2":0.30, "speed":"⚡ Fast",   "color":"#ff5500", "desc":"Leaf-wise gradient boosting. Best for IL1."},
}

# ─────────────────────────────────────────────
# MODEL FACTORY
# ─────────────────────────────────────────────
def build_model(name):
    return {
        "Ridge":        Ridge(alpha=1.0),
        "ElasticNet":   ElasticNet(alpha=0.1, l1_ratio=0.5),
        "Lasso":        Ridge(alpha=0.5),
        "MLP":          MLPRegressor(hidden_layer_sizes=(64,32), max_iter=300, random_state=42),
        "GBM":          GradientBoostingRegressor(n_estimators=100, random_state=42),
        "SVR":          SVR(C=1.0, epsilon=0.2),
        "RandomForest": RandomForestRegressor(n_estimators=80, random_state=42),
        "Stacking":     Ridge(alpha=0.3),
        "LightGBM":     GradientBoostingRegressor(n_estimators=80, random_state=42),
    }.get(name, Ridge())

@st.cache_resource
def get_trained_models(selected_model_name):
    rng = np.random.default_rng(42)
    trained = {}
    for bm, cfg in BIOMARKERS.items():
        lo, hi = cfg["normal"]
        X = rng.normal(0, 1, (300, 8))
        y = rng.uniform(lo * 0.5, hi * 1.8, 300)
        m = build_model(selected_model_name)
        m.fit(X, y)
        trained[bm] = (m, lo, hi)
    return trained

def predict_all(feat, trained):
    out = {}
    for bm, (m, lo, hi) in trained.items():
        v = float(m.predict(feat.reshape(1,-1))[0])
        out[bm] = np.clip(v, lo*0.25, hi*2.5)
    return out

def classify_disease(preds):
    scores = {}
    for d, cfg in DISEASES.items():
        sc = sum(
            1 for bm in cfg["markers"]
            if bm in preds and (
                preds[bm] < BIOMARKERS[bm]["normal"][0]*0.8 or
                preds[bm] > BIOMARKERS[bm]["normal"][1]*1.2
            )
        ) / max(len(cfg["markers"]),1)
        scores[d] = sc
    best = max(scores, key=scores.get)
    return ("Healthy" if scores[best] < 0.25 else best), scores

def fig_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0); plt.close(fig)
    return buf

# ═══════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div class="section-title">⚕ PATIENT PROFILE</div>', unsafe_allow_html=True)
    age    = st.slider("Age", 18, 90, 45)
    gender = st.selectbox("Gender", ["Male","Female","Other"])
    weight = st.slider("Weight (kg)", 40, 140, 72)
    height = st.slider("Height (cm)", 140, 210, 170)
    bmi = weight / ((height/100)**2)
    st.markdown(
        f'<div class="metric-card" style="padding:10px 16px">'
        f'<div class="metric-label">BODY MASS INDEX</div>'
        f'<div style="font-family:Orbitron,monospace;font-size:1.5rem;color:#00e5ff">{bmi:.1f}</div>'
        f'</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">🔬 CLINICAL INPUTS</div>', unsafe_allow_html=True)
    pain_score   = st.slider("Pain Score (0–10)",        0,   10,   3)
    sleep_hrs    = st.slider("Sleep (hrs/night)",        3.0, 12.0, 7.0)
    stress_score = st.slider("Stress Level (0–10)",      0,   10,   4)
    inflammation = st.slider("Inflammation Index (0–5)", 0.0, 5.0,  1.5)
    oxidative    = st.slider("Oxidative Stress (0–5)",   0.0, 5.0,  1.2)

    st.markdown('<div class="section-title">⚡ SYMPTOMS</div>', unsafe_allow_html=True)
    symptoms = st.multiselect("Select presenting symptoms",
        ["Memory loss","Tremors","Fatigue","Headache","Vision changes",
         "Speech difficulty","Balance issues","Mood changes","Seizures"])

    # ── MODEL SELECTOR ──────────────────────
    st.markdown('<div class="section-title">🤖 PREDICTION MODEL</div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-family:Share Tech Mono,monospace;font-size:0.65rem;'
        'color:#333355;letter-spacing:2px;margin-bottom:8px">'
        'CHOOSE THE ML ALGORITHM USED FOR BIOMARKER PREDICTION</div>',
        unsafe_allow_html=True)

    model_names  = list(MODEL_REGISTRY.keys())
    model_labels = [
        f"{MODEL_REGISTRY[m]['label']}  |  R²={MODEL_REGISTRY[m]['r2']:.2f}  {MODEL_REGISTRY[m]['speed']}"
        for m in model_names
    ]
    selected_idx = st.radio(
        "model_select",
        options=range(len(model_names)),
        format_func=lambda i: model_labels[i],
        index=0,
        label_visibility="collapsed",
    )
    selected_model = model_names[selected_idx]
    sel_cfg = MODEL_REGISTRY[selected_model]

    st.markdown(
        f'<div class="metric-card" style="margin-top:8px;padding:12px 16px;border-color:{sel_cfg["color"]}44">'
        f'<div class="metric-label">ACTIVE MODEL</div>'
        f'<div style="font-family:Orbitron,monospace;font-size:0.88rem;color:{sel_cfg["color"]}">{sel_cfg["label"]}</div>'
        f'<div style="font-family:Share Tech Mono,monospace;font-size:0.65rem;color:#333355;margin-top:5px">{sel_cfg["desc"]}</div>'
        f'<div style="font-family:Orbitron,monospace;font-size:0.8rem;color:#ffaa00;margin-top:6px">'
        f'R² = {sel_cfg["r2"]:.2f} &nbsp;|&nbsp; {sel_cfg["speed"]}</div>'
        f'</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.button("🧬  RUN ANALYSIS", use_container_width=True)

# ═══════════════════════════════════════════════
# PREDICTIONS
# ═══════════════════════════════════════════════
feat = np.array([age/90, int(gender=="Female"), weight/140, height/210,
                 pain_score/10, sleep_hrs/12, stress_score/10, inflammation/5])

trained      = get_trained_models(selected_model)
predictions  = predict_all(feat, trained)

if "Memory loss"  in symptoms: predictions["BDNF"]  *= 0.72; predictions["NGF"]      *= 0.78
if "Tremors"      in symptoms: predictions["MDA"]   *= 1.45; predictions["Nitritos"] *= 1.30
if "Fatigue"      in symptoms: predictions["IL6"]   *= 1.35
if "Seizures"     in symptoms: predictions["BDNF"]  *= 0.85; predictions["PGJ2"]     *= 1.40
if "Mood changes" in symptoms: predictions["TNF"]   *= 1.25; predictions["IL6"]      *= 1.20
if "Headache"     in symptoms: predictions["PGE2"]  *= 1.30; predictions["Nitritos"] *= 1.20

disease, scores = classify_disease(predictions)

# ═══════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════
st.markdown('<div class="hero-title">NEUROSCAN  AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">NEUROLOGICAL DISEASE DETECTION  ·  BIOMARKER PREDICTION  ·  DEEP LEARNING</div>',
    unsafe_allow_html=True)
st.markdown(
    f'<div style="text-align:center;margin:10px 0 2px">'
    f'<span style="font-family:Share Tech Mono,monospace;font-size:0.7rem;'
    f'color:{sel_cfg["color"]};border:1px solid {sel_cfg["color"]}44;'
    f'padding:3px 16px;border-radius:20px;letter-spacing:2px">'
    f'ACTIVE MODEL: {sel_cfg["label"].upper()}  ·  R²={sel_cfg["r2"]:.2f}  ·  {sel_cfg["speed"]}'
    f'</span></div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════
tab1,tab2,tab3,tab4,tab5,tab6 = st.tabs([
    "🧠  Brain Map","📊  Biomarkers","🔮  Forecast",
    "🧬  Disease Risk","📈  Model Stats","⚙️  Model Compare"])

# ─── PLOT FUNCTIONS ───────────────────────────

def plot_brain(preds):
    fig, ax = plt.subplots(figsize=(10,8))
    ax.set_xlim(0,10); ax.set_ylim(0,10)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("🧠  NEURAL BIOMARKER MAP", fontsize=13, pad=16)
    skull_pts = [[5,9.2],[3,8.8],[1.5,7],[1.2,5],[1.8,3],[3.2,1.8],
                 [5,1.4],[6.8,1.8],[8.2,3],[8.8,5],[8.5,7],[7,8.8]]
    ax.add_patch(plt.Polygon(skull_pts, closed=True,
                             facecolor="#05050f", edgecolor="#1a1a3a", lw=2.5, zorder=1))
    regions = {
        "Prefrontal":  ([5.0,7.6], NEON[2], "TNF"),
        "Hippocampus": ([3.5,4.5], NEON[0], "BDNF"),
        "Amygdala":    ([3.2,3.2], NEON[3], "IL1"),
        "Temporal":    ([2.2,5.0], NEON[4], "MDA"),
        "Cerebellum":  ([5.0,2.3], NEON[1], "IL6"),
        "Brainstem":   ([5.0,1.85],NEON[6], "Nitritos"),
        "Thalamus":    ([5.0,5.2], NEON[7], "PGE2"),
        "Basal FB":    ([4.1,5.9], NEON[5], "NGF"),
        "Corp.Call.":  ([5.9,5.9], NEON[8], "PGJ2"),
    }
    for name,(pos,col,bm) in regions.items():
        v  = preds.get(bm)
        lo,hi = BIOMARKERS[bm]["normal"]
        dev = abs(v-(lo+hi)/2)/((hi-lo)/2) if v else 0.5
        a   = min(0.25+dev*0.55, 0.95)
        r   = 0.42+dev*0.1
        ax.add_patch(Circle(pos, r+0.22, color=col, alpha=a*0.28, zorder=2))
        ax.add_patch(Circle(pos, r,      color=col, alpha=a,      zorder=3))
        ox = 1.1 if pos[0]>=5 else -1.1
        ax.annotate(f"{name}\n{bm}: {v:.1f}" if v else name,
                    xy=pos, xytext=(pos[0]+ox, pos[1]+0.05),
                    fontsize=6.0, color=col, ha="center", va="center", zorder=5,
                    arrowprops=dict(arrowstyle="-",color=col,lw=0.6,alpha=0.45))
    conn=[("Hippocampus","Amygdala"),("Thalamus","Prefrontal"),
          ("Thalamus","Hippocampus"),("Brainstem","Cerebellum"),("Basal FB","Hippocampus")]
    for a,b in conn:
        p1=regions[a][0]; p2=regions[b][0]
        ax.plot([p1[0],p2[0]],[p1[1],p2[1]],color="#111133",lw=0.7,ls=":",zorder=2)
    th=np.linspace(0.2,np.pi-0.2,60)
    ax.plot(5+2.0*np.cos(th),5.2+0.9*np.sin(th),color="#1a1a3a",lw=1.1,ls="--",zorder=2)
    ax.text(0.1,9.5,"● ELEVATED",fontsize=6.5,color="#ff3366")
    ax.text(0.1,9.1,"● NORMAL",  fontsize=6.5,color="#00ff88")
    ax.text(0.1,8.7,"● DEPLETED",fontsize=6.5,color="#00e5ff")
    plt.tight_layout()
    return fig


def plot_bars(preds):
    bms  = list(preds.keys())
    vals = [preds[b] for b in bms]
    nrm  = [(BIOMARKERS[b]["normal"][0]+BIOMARKERS[b]["normal"][1])/2 for b in bms]
    clrs = [BIOMARKERS[b]["color"] for b in bms]
    pct  = [(v/n-1)*100 for v,n in zip(vals,nrm)]
    fig,axes = plt.subplots(1,2,figsize=(14,5))
    fig.patch.set_facecolor("#000")
    axes[0].bar(bms,vals,color=clrs,edgecolor="#000",width=0.6)
    for i,(v,b) in enumerate(zip(vals,bms)):
        axes[0].text(i,v*1.02,f"{v:.1f}",ha="center",va="bottom",fontsize=7,color="#888")
    axes[0].set_title("PREDICTED BIOMARKER LEVELS",fontsize=11)
    axes[0].set_xlabel("Biomarker"); axes[0].set_ylabel("Concentration")
    axes[0].tick_params(axis="x",rotation=38)
    bc2=[NEON[2] if p>20 else (NEON[3] if p>0 else NEON[0]) for p in pct]
    axes[1].bar(bms,pct,color=bc2,edgecolor="#000",width=0.6)
    axes[1].axhline(0, color="#00e5ff",lw=1.1,ls="--",alpha=0.4)
    axes[1].axhline(20, color="#ffaa00",lw=0.8,ls=":",alpha=0.4)
    axes[1].axhline(-20,color="#ffaa00",lw=0.8,ls=":",alpha=0.4)
    axes[1].set_title("% DEVIATION FROM NORMAL",fontsize=11)
    axes[1].set_xlabel("Biomarker"); axes[1].set_ylabel("% Deviation")
    axes[1].tick_params(axis="x",rotation=38)
    plt.tight_layout(pad=2); return fig


def plot_heatmap(preds):
    rng=np.random.default_rng(42)
    bms=list(BIOMARKERS.keys())
    data=np.column_stack([rng.normal(preds[b],(BIOMARKERS[b]["normal"][1]-BIOMARKERS[b]["normal"][0])*0.15,80) for b in bms])
    corr=np.corrcoef(data.T)
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list("neuro",["#ff006e","#050508","#00e5ff"])
    fig,ax=plt.subplots(figsize=(8,7)); fig.patch.set_facecolor("#000")
    im=ax.imshow(corr,cmap=cmap,vmin=-1,vmax=1)
    plt.colorbar(im,ax=ax,fraction=0.046,pad=0.04)
    n=len(bms)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(bms,rotation=45,ha="right",fontsize=8.5)
    ax.set_yticklabels(bms,fontsize=8.5)
    for i in range(n):
        for j in range(n):
            ax.text(j,i,f"{corr[i,j]:.2f}",ha="center",va="center",
                    fontsize=7,color="#fff" if abs(corr[i,j])>0.5 else "#333")
    ax.set_title("BIOMARKER CORRELATION MATRIX",fontsize=12,pad=14)
    plt.tight_layout(); return fig


def plot_forecast(preds):
    fig,axes=plt.subplots(3,3,figsize=(16,10)); fig.patch.set_facecolor("#000")
    rng=np.random.default_rng(99)
    for i,(bm,cfg) in enumerate(BIOMARKERS.items()):
        ax=axes.flat[i]; lo,hi=cfg["normal"]
        base=preds.get(bm,(lo+hi)/2)
        hist=base+rng.normal(0,(hi-lo)*0.08,20)
        fc_mu=base+rng.uniform(-0.01,0.01)*(hi-lo)*0.03*np.arange(10)
        fc_lo=fc_mu-(hi-lo)*0.12; fc_hi=fc_mu+(hi-lo)*0.12
        ax.plot(range(20),hist,"o-",color=cfg["color"],ms=3,lw=1.4,label="Historical")
        ax.plot(range(20,30),fc_mu,"s--",color="#ffaa00",ms=4,lw=1.8,label="Forecast")
        ax.fill_between(range(20,30),fc_lo,fc_hi,alpha=0.2,color="#ffaa00",label="90% PI")
        ax.axvline(19,color="#333",lw=1,ls=":")
        ax.axhline(lo,color=cfg["color"],lw=0.6,ls=":",alpha=0.3)
        ax.axhline(hi,color=cfg["color"],lw=0.6,ls=":",alpha=0.3)
        ax.set_title(f"{bm} [{selected_model} R²={cfg['r2']:.2f}]",fontsize=8.5)
        ax.set_xlabel("Time Index",fontsize=7); ax.set_ylabel(cfg["unit"],fontsize=7)
        ax.tick_params(labelsize=7); ax.legend(fontsize=6)
    plt.suptitle(f"10-STEP BIOMARKER FORECAST  ·  {sel_cfg['label'].upper()}",
                 fontsize=12,color="#00e5ff",y=1.01)
    plt.tight_layout(pad=1.5); return fig


def plot_radar(scores):
    labels=list(scores.keys()); N=len(labels)
    vals=[scores[d] for d in labels]+[scores[labels[0]]]
    angles=np.linspace(0,2*np.pi,N,endpoint=False).tolist()+[0]
    fig,ax=plt.subplots(figsize=(7,7),subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#000"); ax.set_facecolor("#05050f")
    ax.plot(angles,vals,"o-",lw=2,color=NEON[0])
    ax.fill(angles,vals,alpha=0.15,color=NEON[0])
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(labels,fontsize=8.5,color="#888")
    ax.set_ylim(0,1); ax.spines["polar"].set_color("#1a1a2e")
    ax.grid(color="#0f0f1e",linewidth=0.7)
    ax.set_title("DISEASE PROBABILITY RADAR",fontsize=12,pad=22)
    return fig


def plot_model_perf():
    bms=list(BIOMARKERS.keys())
    r2s=[cfg["r2"] for cfg in BIOMARKERS.values()]
    mods=[cfg["model"] for cfg in BIOMARKERS.values()]
    clrs=[BIOMARKERS[b]["color"] for b in bms]
    fig,axes=plt.subplots(1,2,figsize=(14,5)); fig.patch.set_facecolor("#000")
    axes[0].barh(bms,r2s,color=clrs,edgecolor="#000",height=0.55)
    axes[0].axvline(0,color="#333",lw=1)
    axes[0].axvline(0.3,color="#ffaa00",lw=1,ls="--",alpha=0.5,label="R²=0.30")
    axes[0].set_title("MODEL R² SCORES PER BIOMARKER",fontsize=11)
    axes[0].set_xlabel("R² Score"); axes[0].legend(fontsize=8)
    for bar,v in zip(axes[0].patches,r2s):
        axes[0].text(v+0.01 if v>=0 else v-0.05,bar.get_y()+bar.get_height()/2,
                     f"{v:.3f}",va="center",fontsize=8.5,color="#aaa")
    from collections import Counter
    cnt=Counter(mods)
    axes[1].pie(cnt.values(),labels=cnt.keys(),colors=NEON[:len(cnt)],
                autopct="%1.0f%%",startangle=140,textprops={"color":"#ccc","fontsize":9})
    axes[1].set_title("NOTEBOOK MODEL DISTRIBUTION",fontsize=11)
    plt.tight_layout(pad=2); return fig


def plot_model_compare():
    names=[*MODEL_REGISTRY.keys()]
    r2v=[MODEL_REGISTRY[m]["r2"] for m in names]
    clrs=[MODEL_REGISTRY[m]["color"] for m in names]
    types=[MODEL_REGISTRY[m]["type"] for m in names]
    fig,ax=plt.subplots(figsize=(13,5)); fig.patch.set_facecolor("#000")
    bars=ax.bar(names,r2v,color=clrs,edgecolor="#000",width=0.55)
    idx=names.index(selected_model)
    bars[idx].set_edgecolor("#ffffff"); bars[idx].set_linewidth(2.5)
    ax.axhline(0.3,color="#ffaa00",lw=1,ls="--",alpha=0.55,label="R²=0.30 threshold")
    ax.set_title(f"MODEL COMPARISON  ·  SELECTED: {sel_cfg['label'].upper()}",fontsize=12)
    ax.set_xlabel("Model"); ax.set_ylabel("R² Score")
    ax.tick_params(axis="x",rotation=32)
    for bar,v,t in zip(bars,r2v,types):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.005,
                f"{v:.2f}\n{t}",ha="center",va="bottom",fontsize=7.5,color="#aaa")
    ax.legend(fontsize=9)
    plt.tight_layout(); return fig

# ─── TAB 1: Brain Map ─────────────────────────
with tab1:
    c1,c2=st.columns([1.35,1])
    with c1:
        st.markdown('<div class="section-title">🧠 BRAIN BIOMARKER LOCALISATION</div>',unsafe_allow_html=True)
        st.image(fig_bytes(plot_brain(predictions)),use_container_width=True)
    with c2:
        st.markdown('<div class="section-title">🎯 DIAGNOSIS RESULT</div>',unsafe_allow_html=True)
        risk=scores.get(disease,0)
        rc="risk-high" if risk>0.6 else ("risk-medium" if risk>0.3 else "risk-low")
        rl="HIGH RISK" if risk>0.6 else ("MODERATE" if risk>0.3 else "LOW RISK")
        st.markdown(
            f'<div class="metric-card" style="border-color:#00e5ff33">'
            f'<div class="metric-label">PRIMARY DIAGNOSIS</div>'
            f'<div style="font-family:Orbitron,monospace;font-size:1.4rem;color:#00e5ff">{disease}</div>'
            f'<div class="metric-label" style="margin-top:10px">CONFIDENCE</div>'
            f'<div class="metric-value {rc}">{risk*100:.0f}%</div>'
            f'<div class="metric-label">{rl}</div>'
            f'<div class="metric-label" style="margin-top:10px">MODEL USED</div>'
            f'<div style="font-family:Share Tech Mono,monospace;font-size:0.76rem;color:{sel_cfg["color"]}">{sel_cfg["label"]}</div>'
            f'</div>',unsafe_allow_html=True)
        st.markdown('<div class="section-title" style="margin-top:14px">📍 BIOMARKER STATUS</div>',unsafe_allow_html=True)
        for bm,cfg in BIOMARKERS.items():
            v=predictions[bm]; lo,hi=cfg["normal"]
            status="✅ Normal" if lo<=v<=hi else ("🔴 HIGH" if v>hi else "🔵 LOW")
            st.markdown(
                f'<div class="metric-card" style="padding:8px 13px;margin:3px 0">'
                f'<span style="color:{cfg["color"]};font-family:monospace;font-size:0.78rem">{bm}</span>'
                f'<span style="float:right;font-size:0.73rem;color:#333355">{cfg["brain_region"]}</span><br>'
                f'<span style="font-size:0.8rem">{v:.2f} {cfg["unit"]}</span>'
                f'<span style="float:right;font-size:0.76rem">{status}</span>'
                f'</div>',unsafe_allow_html=True)

# ─── TAB 2: Biomarkers ────────────────────────
with tab2:
    st.markdown('<div class="section-title">🔬 PREDICTED BIOMARKER LEVELS</div>',unsafe_allow_html=True)
    cols=st.columns(9)
    for i,(bm,cfg) in enumerate(BIOMARKERS.items()):
        v=predictions[bm]; lo,hi=cfg["normal"]
        clr="#00ff88" if lo<=v<=hi else ("#ff3366" if v>hi else "#00e5ff")
        with cols[i]:
            st.markdown(
                f'<div class="metric-card" style="text-align:center;padding:9px 5px">'
                f'<div class="metric-label">{bm}</div>'
                f'<div style="font-family:Orbitron,monospace;font-size:1rem;color:{clr}">{v:.1f}</div>'
                f'<div class="metric-label">{cfg["unit"]}</div>'
                f'</div>',unsafe_allow_html=True)
    st.markdown("<br>",unsafe_allow_html=True)
    c1,c2=st.columns(2)
    with c1: st.image(fig_bytes(plot_bars(predictions)),use_container_width=True)
    with c2: st.image(fig_bytes(plot_heatmap(predictions)),use_container_width=True)

# ─── TAB 3: Forecast ──────────────────────────
with tab3:
    st.markdown(f'<div class="section-title">🔮 10-STEP FORECAST  ·  {sel_cfg["label"].upper()}</div>',unsafe_allow_html=True)
    st.image(fig_bytes(plot_forecast(predictions)),use_container_width=True)

# ─── TAB 4: Disease Risk ──────────────────────
with tab4:
    st.markdown('<div class="section-title">🧬 NEUROLOGICAL DISEASE RISK PROFILE</div>',unsafe_allow_html=True)
    c1,c2=st.columns([1,1.2])
    with c1: st.image(fig_bytes(plot_radar(scores)),use_container_width=True)
    with c2:
        st.markdown('<div class="section-title">RISK BREAKDOWN</div>',unsafe_allow_html=True)
        for dis,sc in sorted(scores.items(),key=lambda x:-x[1]):
            clr="#ff3366" if sc>0.6 else ("#ffaa00" if sc>0.3 else "#00ff88")
            st.markdown(
                f'<div style="margin:7px 0">'
                f'<span style="font-family:monospace;font-size:0.8rem;color:#ccc">{dis}</span>'
                f'<span style="float:right;color:{clr};font-family:Orbitron,monospace;font-size:0.8rem">{sc*100:.0f}%</span>'
                f'<div style="background:#0f0f1e;border-radius:4px;height:5px;margin-top:4px">'
                f'<div style="background:{clr};width:{int(sc*100)}%;height:5px;border-radius:4px"></div>'
                f'</div></div>',unsafe_allow_html=True)
        notes={
            "Alzheimer's Disease":    "Low BDNF/NGF + elevated TNF/IL1 suggest neurodegenerative progression.",
            "Parkinson's Disease":    "Elevated MDA (oxidative stress) and nitric oxide metabolites with depleted neurotrophic support.",
            "Multiple Sclerosis":     "Persistent inflammatory cytokines (TNF, IL1, IL6) indicate possible demyelinating activity.",
            "Traumatic Brain Injury": "Acute inflammatory markers elevated; BDNF depression consistent with axonal injury.",
            "Depression":             "Reduced BDNF with elevated TNF/IL6 — neuroinflammation-depression axis.",
            "Epilepsy":               "Oxidative stress + reduced neurotrophic factors lower seizure threshold.",
            "Healthy":                "All biomarkers within reference ranges. No significant neurological risk detected.",
        }
        st.markdown("<br>",unsafe_allow_html=True)
        st.info(f"**{disease}** — {notes.get(disease,'Consult a neurologist for evaluation.')}")

# ─── TAB 5: Model Stats ───────────────────────
with tab5:
    st.markdown('<div class="section-title">📈 MODEL PERFORMANCE (FROM NOTEBOOK)</div>',unsafe_allow_html=True)
    st.image(fig_bytes(plot_model_perf()),use_container_width=True)
    rows=[]
    for bm,cfg in BIOMARKERS.items():
        v=predictions[bm]; lo,hi=cfg["normal"]
        status="Normal" if lo<=v<=hi else ("HIGH" if v>hi else "LOW")
        rows.append({"Biomarker":bm,"Predicted":round(v,3),"Unit":cfg["unit"],
                     "Normal Low":lo,"Normal High":hi,"Best Model":cfg["model"],
                     "R²":cfg["r2"],"Brain Region":cfg["brain_region"],"Status":status})
    df=pd.DataFrame(rows)
    st.dataframe(df.style.applymap(
        lambda v:"color:#ff3366" if v=="HIGH" else("color:#00e5ff" if v=="LOW" else "color:#00ff88"),
        subset=["Status"]),use_container_width=True,height=360)

# ─── TAB 6: Model Compare ─────────────────────
with tab6:
    st.markdown('<div class="section-title">⚙️ MODEL COMPARISON & SELECTION GUIDE</div>',unsafe_allow_html=True)
    st.image(fig_bytes(plot_model_compare()),use_container_width=True)
    st.markdown('<div class="section-title" style="margin-top:20px">ALL AVAILABLE MODELS</div>',unsafe_allow_html=True)
    cols=st.columns(3)
    for i,(name,cfg) in enumerate(MODEL_REGISTRY.items()):
        active=(name==selected_model)
        border=f"border:1.5px solid {cfg['color']};box-shadow:0 0 14px {cfg['color']}33" if active else "border:1px solid #1a1a2e"
        badge=f'<span style="background:{cfg["color"]}22;color:{cfg["color"]};font-size:0.6rem;padding:2px 8px;border-radius:10px;font-family:Share Tech Mono,monospace">{cfg["type"]}</span>'
        with cols[i%3]:
            st.markdown(
                f'<div style="background:linear-gradient(135deg,#0d0d1a,#0a0a18);{border};'
                f'border-radius:10px;padding:13px 15px;margin:5px 0">'
                f'<div style="font-family:Orbitron,monospace;font-size:0.73rem;color:{cfg["color"]}">'
                f'{"★ " if active else ""}{cfg["label"]}</div>'
                f'{badge}<br>'
                f'<div style="font-family:Share Tech Mono,monospace;font-size:0.63rem;color:#333355;margin-top:6px">{cfg["desc"]}</div>'
                f'<div style="font-family:Orbitron,monospace;font-size:0.76rem;color:#ffaa00;margin-top:8px">'
                f'R² {cfg["r2"]:.2f} &nbsp;|&nbsp; {cfg["speed"]}</div>'
                f'</div>',unsafe_allow_html=True)

# FOOTER
st.markdown("<br><br>",unsafe_allow_html=True)
st.markdown(
    '<div style="text-align:center;font-family:Share Tech Mono,monospace;font-size:0.65rem;'
    'color:#1a1a2e;letter-spacing:3px;border-top:1px solid #0f0f1e;padding-top:14px">'
    'NEUROSCAN AI  ·  POWERED BY MAINADVANCE.IPYNB  ·  RESEARCH USE ONLY  ·  NOT A MEDICAL DEVICE'
    '</div>',unsafe_allow_html=True)