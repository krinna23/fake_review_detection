import streamlit as st
import numpy as np
import pickle
import os
import re
from scipy.sparse import hstack, csr_matrix

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="ReviewGuard · Fake Review Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

/* ── Root tokens ── */
:root {
    --bg:        #0d0f14;
    --surface:   #13161e;
    --border:    #1f2330;
    --accent:    #00e5a0;
    --accent2:   #ff4d6d;
    --muted:     #5a6070;
    --text:      #e8eaf0;
    --text-dim:  #9098aa;
}

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* Hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
[data-testid="stToolbar"] { display: none; }

/* ── Main container ── */
.block-container {
    padding: 2rem 3rem !important;
    max-width: 1100px !important;
}

/* ── Hero header ── */
.hero {
    border-bottom: 1px solid var(--border);
    padding-bottom: 1.5rem;
    margin-bottom: 2rem;
}
.hero-badge {
    display: inline-block;
    background: rgba(0,229,160,0.1);
    border: 1px solid rgba(0,229,160,0.3);
    color: var(--accent);
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    padding: 4px 12px;
    border-radius: 20px;
    margin-bottom: 0.8rem;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.02em;
    margin: 0.3rem 0 0.6rem 0;
    background: linear-gradient(135deg, #e8eaf0 0%, #9098aa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    color: var(--text-dim);
    font-size: 1rem;
    font-weight: 300;
    max-width: 520px;
    line-height: 1.6;
}

/* ── Stat cards ── */
.stats-row {
    display: flex;
    gap: 1rem;
    margin-bottom: 2rem;
}
.stat-card {
    flex: 1;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.1rem 1.4rem;
}
.stat-label {
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.3rem;
}
.stat-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.7rem;
    font-weight: 700;
    color: var(--accent);
    line-height: 1;
}
.stat-desc {
    font-size: 0.75rem;
    color: var(--text-dim);
    margin-top: 0.25rem;
}

/* ── Input card ── */
.input-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.8rem;
    margin-bottom: 1.5rem;
}
.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    color: var(--text);
    margin-bottom: 1rem;
}

/* ── Textarea ── */
.stTextArea textarea {
    background: #0a0c11 !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 12px 14px !important;
    transition: border-color 0.2s;
}
.stTextArea textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(0,229,160,0.08) !important;
}

/* ── Slider ── */
.stSlider [data-baseweb="slider"] {
    padding-top: 6px;
}
.stSlider [data-baseweb="thumb"] {
    background: var(--accent) !important;
    border: none !important;
}
.stSlider [data-baseweb="track-fill"] {
    background: var(--accent) !important;
}

/* ── Labels ── */
label, .stTextArea label, .stSlider label, .stSelectbox label {
    color: var(--text-dim) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}

/* ── Button ── */
.stButton > button {
    background: var(--accent) !important;
    color: #0a0c11 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.05em !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.65rem 2rem !important;
    width: 100% !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: #00ffb3 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 24px rgba(0,229,160,0.25) !important;
}

/* ── Result card ── */
.result-card {
    border-radius: 16px;
    padding: 2rem;
    margin: 1.5rem 0;
    border: 1px solid;
    position: relative;
    overflow: hidden;
}
.result-fake {
    background: rgba(255,77,109,0.07);
    border-color: rgba(255,77,109,0.3);
}
.result-real {
    background: rgba(0,229,160,0.06);
    border-color: rgba(0,229,160,0.3);
}
.result-verdict {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    letter-spacing: -0.01em;
    margin-bottom: 0.4rem;
}
.verdict-fake { color: var(--accent2); }
.verdict-real { color: var(--accent); }
.result-explain {
    color: var(--text-dim);
    font-size: 0.9rem;
    font-weight: 300;
    max-width: 480px;
    line-height: 1.6;
}
.confidence-label {
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 1.2rem 0 0.4rem 0;
}
.conf-bar-wrap {
    background: rgba(255,255,255,0.06);
    border-radius: 99px;
    height: 8px;
    overflow: hidden;
    width: 100%;
    max-width: 340px;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 0.6s ease;
}
.conf-bar-fake { background: linear-gradient(90deg, #ff4d6d, #ff8fa3); }
.conf-bar-real { background: linear-gradient(90deg, #00e5a0, #00ffb3); }
.conf-pct {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    margin-top: 0.5rem;
}

/* ── Feature pills ── */
.feature-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 1.2rem;
}
.feature-pill {
    background: rgba(255,255,255,0.04);
    border: 1px solid var(--border);
    border-radius: 99px;
    padding: 4px 12px;
    font-size: 0.75rem;
    color: var(--text-dim);
}
.feature-pill span {
    color: var(--text);
    font-weight: 500;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1.2rem !important;
}
.sidebar-logo {
    font-family: 'Syne', sans-serif;
    font-size: 1.15rem;
    font-weight: 800;
    color: var(--accent);
    letter-spacing: -0.01em;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 8px;
}
.sidebar-section {
    font-family: 'Syne', sans-serif;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 1.5rem 0 0.6rem 0;
}
.metric-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    font-size: 0.82rem;
}
.metric-name { color: var(--text-dim); }
.metric-val  { color: var(--text); font-weight: 500; font-family: 'Syne', sans-serif; }

/* ── History list ── */
.hist-item {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 0.6rem;
    font-size: 0.82rem;
}
.hist-text {
    color: var(--text-dim);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 200px;
    margin-bottom: 4px;
}
.hist-label-fake { color: var(--accent2); font-weight: 600; font-family: 'Syne', sans-serif; font-size: 0.75rem; }
.hist-label-real { color: var(--accent);  font-weight: 600; font-family: 'Syne', sans-serif; font-size: 0.75rem; }

/* Selectbox */
.stSelectbox > div > div {
    background: #0a0c11 !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
}

/* Number input */
.stNumberInput input {
    background: #0a0c11 !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
}

/* Divider */
hr { border-color: var(--border) !important; }

/* Spinner */
.stSpinner > div { border-top-color: var(--accent) !important; }

/* Warning / info */
.stAlert { border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)


# ── Model Loading ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    model_path = "fake_review_model.pkl"
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            return pickle.load(f)
    return None


def extract_meta(text: str, rating: float) -> np.ndarray:
    text_len    = len(text)
    word_count  = len(text.split())
    avg_wl      = np.mean([len(w) for w in text.split()]) if text.split() else 0
    exclaim     = text.count("!")
    caps_ratio  = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    return np.array([[rating, text_len, word_count, avg_wl, exclaim, caps_ratio]])


def predict(text: str, rating: float, bundle):
    tfidf  = bundle["tfidf"]
    model  = bundle["model"]
    tfidf_feat = tfidf.transform([text])
    meta_feat  = csr_matrix(extract_meta(text, rating))
    X = hstack([tfidf_feat, meta_feat])
    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    return int(pred), float(proba[1])   # 1 = fake


# ── Session state ─────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🛡️ ReviewGuard</div>', unsafe_allow_html=True)

    bundle = load_model()
    status = "✓ Loaded" if bundle else "✗ Not found"
    color  = "#00e5a0" if bundle else "#ff4d6d"
    st.markdown(f'<div style="font-size:0.8rem;color:{color};margin-bottom:1rem;">{status} — fake_review_model.pkl</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Model Performance</div>', unsafe_allow_html=True)
    for label, val in [("Algorithm","Logistic Regression"), ("Test Accuracy","93.64%"),
                       ("ROC-AUC","0.9837"), ("CV Accuracy","92.94% ± 0.72%"),
                       ("Train Samples","32,345"), ("Features","TF-IDF + Meta")]:
        st.markdown(f'<div class="metric-row"><span class="metric-name">{label}</span><span class="metric-val">{val}</span></div>', unsafe_allow_html=True)

    if st.session_state.history:
        st.markdown('<div class="sidebar-section">Recent Scans</div>', unsafe_allow_html=True)
        for item in reversed(st.session_state.history[-8:]):
            lbl_cls = "hist-label-fake" if item["fake"] else "hist-label-real"
            lbl_txt = "FAKE" if item["fake"] else "REAL"
            conf    = item["conf"]
            st.markdown(f"""
            <div class="hist-item">
                <div class="hist-text">{item['text'][:60]}…</div>
                <div class="{lbl_cls}">{lbl_txt} · {conf:.0%}</div>
            </div>""", unsafe_allow_html=True)

        if st.button("Clear History", key="clear_hist"):
            st.session_state.history = []
            st.rerun()


# ── Main Content ──────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">🛡️ AI-Powered Detection</div>
    <div class="hero-title">Fake Review Detector</div>
    <div class="hero-sub">Instantly classify product reviews as authentic or AI-generated using a 93.6% accurate machine learning model trained on 40,000+ reviews.</div>
</div>
""", unsafe_allow_html=True)

# Stats row
st.markdown("""
<div class="stats-row">
    <div class="stat-card">
        <div class="stat-label">Accuracy</div>
        <div class="stat-value">93.6%</div>
        <div class="stat-desc">On held-out test set</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">ROC-AUC</div>
        <div class="stat-value">0.984</div>
        <div class="stat-desc">Near-perfect separation</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">Training Data</div>
        <div class="stat-value">40K+</div>
        <div class="stat-desc">Balanced real/fake reviews</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">Features</div>
        <div class="stat-value">50K+</div>
        <div class="stat-desc">TF-IDF + linguistic signals</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Input Section ─────────────────────────────────────────────
st.markdown('<div class="input-card">', unsafe_allow_html=True)
st.markdown('<div class="card-title">Analyse a Review</div>', unsafe_allow_html=True)

col_text, col_side = st.columns([3, 1], gap="large")

with col_text:
    review_text = st.text_area(
        "Review Text",
        placeholder="Paste a product review here to check if it's genuine or AI-generated…",
        height=160,
        key="review_input",
    )

with col_side:
    rating = st.slider("Star Rating", min_value=1.0, max_value=5.0, value=5.0, step=0.5)
    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("🔍  Analyse", key="analyse_btn")

st.markdown('</div>', unsafe_allow_html=True)

# ── Batch Upload ──────────────────────────────────────────────
with st.expander("📂  Batch analyse from CSV"):
    uploaded = st.file_uploader("Upload CSV with columns: `text_`, `rating` (optional)", type=["csv"])
    if uploaded and bundle:
        import pandas as pd
        df_up = pd.read_csv(uploaded)
        if "text_" in df_up.columns:
            df_up["rating"] = pd.to_numeric(df_up.get("rating", 5.0), errors="coerce").fillna(5.0)
            preds, confs = [], []
            with st.spinner("Analysing…"):
                for _, row in df_up.iterrows():
                    p, c = predict(str(row["text_"]), float(row["rating"]), bundle)
                    preds.append("Fake (CG)" if p == 1 else "Real (OR)")
                    confs.append(f"{c:.1%}")
            df_up["Prediction"] = preds
            df_up["Confidence"] = confs
            st.dataframe(df_up[["text_","rating","Prediction","Confidence"]], use_container_width=True)
            csv_out = df_up.to_csv(index=False).encode()
            st.download_button("⬇ Download results CSV", csv_out, "results.csv", "text/csv")
        else:
            st.error("CSV must have a `text_` column.")

# ── Result ────────────────────────────────────────────────────
if run_btn:
    if not review_text.strip():
        st.warning("Please enter some review text before analysing.")
    elif bundle is None:
        st.error("Model file `fake_review_model.pkl` not found. Place it in the same directory as app.py.")
    else:
        with st.spinner("Analysing…"):
            pred, fake_prob = predict(review_text.strip(), rating, bundle)

        is_fake   = pred == 1
        conf      = fake_prob if is_fake else 1 - fake_prob
        card_cls  = "result-fake"   if is_fake else "result-real"
        v_cls     = "verdict-fake"  if is_fake else "verdict-real"
        verdict   = "⚠ Likely Fake" if is_fake else "✓ Likely Genuine"
        explain   = ("This review shows strong linguistic patterns associated with AI-generated or "
                     "computer-generated content. Treat with scepticism.")  if is_fake else \
                    ("This review exhibits characteristics consistent with authentic human-written "
                     "feedback. Appears trustworthy.")
        bar_cls   = "conf-bar-fake" if is_fake else "conf-bar-real"
        pct_color = "#ff4d6d"       if is_fake else "#00e5a0"

        # Meta features for display
        wc   = len(review_text.split())
        excl = review_text.count("!")
        cr   = sum(1 for c in review_text if c.isupper()) / max(len(review_text), 1)

        st.markdown(f"""
        <div class="result-card {card_cls}">
            <div class="result-verdict {v_cls}">{verdict}</div>
            <div class="result-explain">{explain}</div>
            <div class="confidence-label">Confidence Score</div>
            <div class="conf-bar-wrap">
                <div class="conf-bar-fill {bar_cls}" style="width:{conf*100:.1f}%"></div>
            </div>
            <div class="conf-pct" style="color:{pct_color}">{conf:.1%}</div>
            <div class="feature-row">
                <div class="feature-pill">⭐ Rating <span>{rating}</span></div>
                <div class="feature-pill">📝 Words <span>{wc}</span></div>
                <div class="feature-pill">❗ Exclamations <span>{excl}</span></div>
                <div class="feature-pill">🔠 Caps ratio <span>{cr:.1%}</span></div>
                <div class="feature-pill">🤖 Fake probability <span>{fake_prob:.1%}</span></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Save to history
        st.session_state.history.append({
            "text": review_text.strip()[:80],
            "fake": is_fake,
            "conf": conf,
        })

# ── Footer ────────────────────────────────────────────────────
st.markdown("""
<hr style="margin-top:3rem">
<div style="display:flex;justify-content:space-between;align-items:center;padding:0.8rem 0;font-size:0.75rem;color:#5a6070;">
    <span>ReviewGuard · Logistic Regression + TF-IDF · 93.6% Accuracy</span>
    <span>Model trained on 40,432 Amazon reviews (CG vs OR)</span>
</div>
""", unsafe_allow_html=True)
