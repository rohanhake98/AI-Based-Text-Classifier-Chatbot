import streamlit as st
import joblib
import numpy as np
import os

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Text Classifier Chatbot",
    page_icon="🤖",
    layout="centered",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 1rem; }

/* ── Hero ── */
.hero-title {
    text-align: center;
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
}
.hero-subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 0.95rem;
    margin-bottom: 1.8rem;
}

/* ── Stat cards ── */
.stat-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    backdrop-filter: blur(6px);
}
.stat-number {
    font-size: 1.8rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-label {
    font-size: 0.72rem;
    color: #64748b;
    margin-top: 0.2rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}

hr.custom { border-color: rgba(255,255,255,0.08); margin: 1.2rem 0; }

/* ── Chat message overrides ── */
[data-testid="stChatMessage"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 14px !important;
    padding: 0.8rem 1rem !important;
    margin-bottom: 0.6rem !important;
}

/* ── Confidence badge ── */
.badge-high   { display:inline-block; padding:2px 10px; border-radius:20px; font-size:0.72rem; font-weight:600; background:rgba(52,211,153,0.18); color:#34d399; }
.badge-medium { display:inline-block; padding:2px 10px; border-radius:20px; font-size:0.72rem; font-weight:600; background:rgba(251,191,36,0.18); color:#fbbf24; }
.badge-low    { display:inline-block; padding:2px 10px; border-radius:20px; font-size:0.72rem; font-weight:600; background:rgba(239,68,68,0.18);  color:#f87171; }
.label-tag    { display:inline-block; padding:2px 10px; border-radius:20px; font-size:0.72rem; font-weight:500; background:rgba(99,102,241,0.22); color:#a5b4fc; margin-left:5px; }

/* ── Chat input ── */
[data-testid="stChatInputTextArea"] {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
}

/* ── Sidebar ── */
.sidebar-title {
    font-size: 0.9rem;
    font-weight: 600;
    color: #e2e8f0;
    margin-bottom: 0.6rem;
}
.prob-row {
    margin-bottom: 0.75rem;
}
.prob-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    color: #cbd5e1;
    margin-bottom: 3px;
}

/* ── Clear button ── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    border-radius: 10px !important;
    color: white !important;
    font-weight: 600 !important;
    width: 100%;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    box-shadow: 0 5px 20px rgba(99,102,241,0.4) !important;
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)

# ─── Constants ──────────────────────────────────────────────────────────────────
RESPONSES = {
    "greeting":    "Hi there! How can I help you today? 👋",
    "goodbye":     "Goodbye! Have a great day! 👋",
    "programming": "Python is a versatile programming language. Scikit-learn is a great library for ML! 🐍",
    "help":        "I can help you with questions about Python, ML, or just have a chat. Try me! 🤝",
    "identity":    "I'm an AI-powered chatbot built with Python & scikit-learn. 🤖",
    "humor":       "Why did the programmer quit his job? Because he didn't get arrays (a raise)! 😄",
    "status":      "I'm doing great, thanks for asking! How about you? 😊",
}
DEFAULT_RESPONSE      = "Sorry, I didn't quite understand that. Try rephrasing!"
CONFIDENCE_THRESHOLD  = 0.30

CATEGORY_COLORS = {
    "greeting":    "#34d399",
    "goodbye":     "#60a5fa",
    "programming": "#f472b6",
    "help":        "#fbbf24",
    "identity":    "#a78bfa",
    "humor":       "#fb923c",
    "status":      "#38bdf8",
}

# ─── Helpers ────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists("model.pkl") or not os.path.exists("vectorizer.pkl"):
        return None, None
    return joblib.load("model.pkl"), joblib.load("vectorizer.pkl")

def confidence_info(conf):
    if conf >= 0.60:
        return "badge-high",   "🟢 High"
    if conf >= 0.35:
        return "badge-medium", "🟡 Medium"
    return "badge-low", "🔴 Low"

def get_all_probs(clf, vect, text):
    vec   = vect.transform([text])
    probs = clf.predict_proba(vec)[0]
    return {cls: float(p) for cls, p in zip(clf.classes_, probs)}

def render_confidence(conf: float, label: str) -> None:
    """Render confidence badge + bar using st.markdown with small, safe HTML."""
    css_cls, badge_text = confidence_info(conf)
    pct        = int(conf * 100)
    bar_color  = CATEGORY_COLORS.get(label, "#6366f1")
    label_html = f'<span class="label-tag">#{label}</span>' if label != "unknown" else ""

    st.markdown(
        f'<span class="{css_cls}">{badge_text} · {pct}%</span>{label_html}',
        unsafe_allow_html=True,
    )
    st.progress(min(conf, 1.0))

# ─── Session State ──────────────────────────────────────────────────────────────
if "messages"        not in st.session_state: st.session_state.messages        = []
if "total_queries"   not in st.session_state: st.session_state.total_queries   = 0
if "categories_hit"  not in st.session_state: st.session_state.categories_hit  = set()
if "last_all_probs"  not in st.session_state: st.session_state.last_all_probs  = {}

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🤖 AI Text Classifier Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Powered by TF-IDF + Multinomial Naive Bayes · scikit-learn</div>', unsafe_allow_html=True)

# ─── Stats Row ──────────────────────────────────────────────────────────────────
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f'<div class="stat-card"><div class="stat-number">{st.session_state.total_queries}</div><div class="stat-label">Messages Sent</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="stat-card"><div class="stat-number">{len(st.session_state.categories_hit)}</div><div class="stat-label">Categories Explored</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="stat-card"><div class="stat-number">7</div><div class="stat-label">Total Categories</div></div>', unsafe_allow_html=True)

st.markdown('<hr class="custom">', unsafe_allow_html=True)

# ─── Load Model ─────────────────────────────────────────────────────────────────
model, vectorizer = load_model()
if model is None or vectorizer is None:
    st.error("⚠️  Model not found. Please run `python train.py` first.")
    st.stop()
assert model is not None
assert vectorizer is not None

# ─── Chat History ───────────────────────────────────────────────────────────────
if not st.session_state.messages:
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown("Hello! I'm your AI chatbot. Ask me anything — about Python, ML, or just say hi! 👋")

for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="🧑"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(msg["content"])
            render_confidence(msg["confidence"], msg["label"])

# ─── Chat Input ─────────────────────────────────────────────────────────────────
user_input = st.chat_input("Type a message… e.g. 'hello', 'tell me a joke', 'what is python'")

if user_input and user_input.strip():
    text = user_input.strip()
    st.session_state.total_queries += 1

    # ── Inference ──
    vec   = vectorizer.transform([text])
    probs = model.predict_proba(vec)[0]
    idx   = int(np.argmax(probs))
    conf  = float(probs[idx])
    label = model.classes_[idx]

    st.session_state.last_all_probs = get_all_probs(model, vectorizer, text)  # type: ignore[arg-type]

    if conf < CONFIDENCE_THRESHOLD:
        response = DEFAULT_RESPONSE + " 🤔"
        label    = "unknown"
    else:
        response = RESPONSES.get(label, DEFAULT_RESPONSE)
        st.session_state.categories_hit.add(label)

    st.session_state.messages.append({"role": "user",      "content": text})
    st.session_state.messages.append({"role": "assistant", "content": response,
                                       "confidence": conf,  "label":  label})
    st.rerun()

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔬 Probability Explorer")
    st.caption("Model confidence for each category on your last message.")

    if st.session_state.last_all_probs:
        sorted_probs = sorted(st.session_state.last_all_probs.items(), key=lambda x: x[1], reverse=True)
        for cat, prob in sorted_probs:
            color = CATEGORY_COLORS.get(cat, "#6366f1")
            pct   = int(prob * 100)
            st.markdown(
                f'<div class="prob-row">'
                f'<div class="prob-label"><span>#{cat}</span>'
                f'<span style="color:{color};font-weight:600;">{pct}%</span></div>'
                f'<div style="background:rgba(255,255,255,0.06);border-radius:6px;height:8px;overflow:hidden;">'
                f'<div style="width:{pct}%;height:100%;background:{color};border-radius:6px;"></div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("Send a message to see probabilities here.")

    st.markdown("---")
    st.markdown("### 🏷️ Categories")
    for cat, color in CATEGORY_COLORS.items():
        st.markdown(
            f'<span style="background:{color}22;color:{color};padding:3px 10px;'
            f'border-radius:20px;font-size:0.8rem;font-weight:600;display:inline-block;margin:3px;">'
            f'#{cat}</span>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages       = []
        st.session_state.total_queries  = 0
        st.session_state.categories_hit = set()
        st.session_state.last_all_probs = {}
        st.rerun()
