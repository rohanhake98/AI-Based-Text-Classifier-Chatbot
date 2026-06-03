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

* {
    font-family: 'Inter', sans-serif;
}

/* ── Dark gradient background ── */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

/* ── Hide default streamlit elements ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 2rem; }

/* ── Title section ── */
.hero-title {
    text-align: center;
    font-size: 2.6rem;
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
    font-size: 1rem;
    margin-bottom: 2rem;
    font-weight: 400;
}

/* ── Chat container ── */
.chat-wrapper {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.5rem;
    max-height: 500px;
    overflow-y: auto;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(10px);
}

/* ── Message bubbles ── */
.msg-user {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 1rem;
}

.bubble-user {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    border-radius: 18px 18px 4px 18px;
    padding: 0.7rem 1.1rem;
    max-width: 72%;
    font-size: 0.95rem;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.3);
}

.msg-bot {
    display: flex;
    justify-content: flex-start;
    margin-bottom: 1rem;
    align-items: flex-end;
    gap: 0.6rem;
}

.bot-avatar {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: linear-gradient(135deg, #34d399, #059669);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1rem;
    flex-shrink: 0;
}

.bubble-bot {
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.1);
    color: #e2e8f0;
    border-radius: 18px 18px 18px 4px;
    padding: 0.7rem 1.1rem;
    max-width: 72%;
    font-size: 0.95rem;
    backdrop-filter: blur(6px);
}

/* ── Confidence badge ── */
.confidence-badge {
    display: inline-block;
    margin-top: 0.4rem;
    font-size: 0.72rem;
    padding: 2px 8px;
    border-radius: 20px;
    font-weight: 600;
}

.conf-high   { background: rgba(52,211,153,0.2); color: #34d399; }
.conf-medium { background: rgba(251,191,36,0.2); color: #fbbf24; }
.conf-low    { background: rgba(239,68,68,0.2);  color: #f87171; }

/* ── Label tag ── */
.label-tag {
    display: inline-block;
    margin-top: 0.3rem;
    font-size: 0.72rem;
    padding: 2px 8px;
    border-radius: 20px;
    background: rgba(99,102,241,0.25);
    color: #a5b4fc;
    font-weight: 500;
    margin-left: 4px;
}

/* ── Stats cards ── */
.stats-grid {
    display: flex;
    gap: 1rem;
    margin-bottom: 1.5rem;
}

.stat-card {
    flex: 1;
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
    font-size: 0.75rem;
    color: #64748b;
    margin-top: 0.2rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* ── Stray divider ── */
hr.custom { border-color: rgba(255,255,255,0.08); margin: 1.5rem 0; }

/* ── Streamlit input box override ── */
.stTextInput > div > div > input {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    padding: 0.75rem 1rem !important;
    font-size: 0.95rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.2) !important;
}

/* ── Button override ── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    border-radius: 12px !important;
    color: white !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.4rem !important;
    transition: all 0.2s ease !important;
    width: 100%;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 24px rgba(99,102,241,0.45) !important;
}

/* ── Confidence bar ── */
.conf-bar-wrap {
    background: rgba(255,255,255,0.06);
    border-radius: 8px;
    height: 6px;
    margin-top: 4px;
    overflow: hidden;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 8px;
    transition: width 0.4s ease;
}
</style>
""", unsafe_allow_html=True)

# ─── Load Model ────────────────────────────────────────────────────────────────
RESPONSES = {
    "greeting":    "Hi there! How can I help you today? 👋",
    "goodbye":     "Goodbye! Have a great day! 👋",
    "programming": "Python is a versatile programming language. Scikit-learn is a great library for ML! 🐍",
    "help":        "I can help you with questions about Python, ML, or just have a chat. Try me! 🤝",
    "identity":    "I'm an AI-powered chatbot built with Python & scikit-learn. 🤖",
    "humor":       "Why did the programmer quit his job? Because he didn't get arrays (a raise)! 😄",
    "status":      "I'm doing great, thanks for asking! How about you? 😊",
}
DEFAULT_RESPONSE  = "Sorry, I didn't quite understand that. Try rephrasing! 🤔"
CONFIDENCE_THRESHOLD = 0.30

CATEGORY_COLORS = {
    "greeting":    "#34d399",
    "goodbye":     "#60a5fa",
    "programming": "#f472b6",
    "help":        "#fbbf24",
    "identity":    "#a78bfa",
    "humor":       "#fb923c",
    "status":      "#38bdf8",
}

@st.cache_resource
def load_model():
    if not os.path.exists("model.pkl") or not os.path.exists("vectorizer.pkl"):
        return None, None
    return joblib.load("model.pkl"), joblib.load("vectorizer.pkl")

def confidence_class(conf):
    if conf >= 0.6: return "conf-high",   "🟢 High"
    if conf >= 0.35: return "conf-medium", "🟡 Medium"
    return "conf-low", "🔴 Low"

def get_all_probabilities(model, vectorizer, text):
    vec = vectorizer.transform([text])
    probs = model.predict_proba(vec)[0]
    return {cls: float(p) for cls, p in zip(model.classes_, probs)}

# ─── Session State ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0
if "categories_hit" not in st.session_state:
    st.session_state.categories_hit = set()

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🤖 AI Text Classifier Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Powered by TF-IDF + Multinomial Naive Bayes · scikit-learn</div>', unsafe_allow_html=True)

# ─── Stats Row ─────────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-number">{st.session_state.total_queries}</div>
        <div class="stat-label">Messages Sent</div>
    </div>""", unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-number">{len(st.session_state.categories_hit)}</div>
        <div class="stat-label">Categories Explored</div>
    </div>""", unsafe_allow_html=True)
with col3:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-number">7</div>
        <div class="stat-label">Total Categories</div>
    </div>""", unsafe_allow_html=True)

st.markdown('<hr class="custom">', unsafe_allow_html=True)

# ─── Load Model ────────────────────────────────────────────────────────────────
model, vectorizer = load_model()
if model is None:
    st.error("⚠️ Model not found. Please run `python train.py` first.")
    st.stop()

# ─── Chat History ──────────────────────────────────────────────────────────────
chat_html = '<div class="chat-wrapper">'

if not st.session_state.messages:
    chat_html += """
    <div class="msg-bot">
        <div class="bot-avatar">🤖</div>
        <div class="bubble-bot">
            Hello! I'm your AI chatbot. Ask me anything — about Python, programming, or just say hi! 👋
        </div>
    </div>"""

for msg in st.session_state.messages:
    if msg["role"] == "user":
        chat_html += f"""
        <div class="msg-user">
            <div class="bubble-user">{msg["content"]}</div>
        </div>"""
    else:
        conf        = msg.get("confidence", 0)
        label       = msg.get("label", "unknown")
        css_cls, conf_text = confidence_class(conf)
        bar_color   = CATEGORY_COLORS.get(label, "#6366f1")
        bar_pct     = int(conf * 100)

        label_tag = f'<span class="label-tag">#{label}</span>' if label != "unknown" else ""
        chat_html += f"""
        <div class="msg-bot">
            <div class="bot-avatar">🤖</div>
            <div class="bubble-bot">
                {msg["content"]}
                <br>
                <span class="confidence-badge {css_cls}">{conf_text} · {bar_pct}%</span>
                {label_tag}
                <div class="conf-bar-wrap" style="margin-top:6px;">
                    <div class="conf-bar-fill" style="width:{bar_pct}%; background:{bar_color};"></div>
                </div>
            </div>
        </div>"""

chat_html += "</div>"
st.markdown(chat_html, unsafe_allow_html=True)

# ─── Input Area ────────────────────────────────────────────────────────────────
with st.form(key="chat_form", clear_on_submit=True):
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        user_input = st.text_input(
            label="message",
            placeholder="Type a message… (e.g. 'hello', 'tell me a joke', 'what is python')",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("Send ➤")

if submitted and user_input.strip():
    text = user_input.strip()
    st.session_state.total_queries += 1

    # Inference
    vec   = vectorizer.transform([text])
    probs = model.predict_proba(vec)[0]
    idx   = np.argmax(probs)
    conf  = float(probs[idx])
    label = model.classes_[idx]

    if conf < CONFIDENCE_THRESHOLD:
        response = DEFAULT_RESPONSE
        label    = "unknown"
    else:
        response = RESPONSES.get(label, DEFAULT_RESPONSE)
        st.session_state.categories_hit.add(label)

    # Append to history
    st.session_state.messages.append({"role": "user",      "content": text})
    st.session_state.messages.append({"role": "assistant", "content": response,
                                       "confidence": conf, "label": label})
    st.rerun()

# ─── Sidebar: Probability Explorer ────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔬 Probability Explorer")
    st.markdown("*See how confident the model is for each category on your last message.*")

    if st.session_state.messages:
        last_user_msg = next(
            (m["content"] for m in reversed(st.session_state.messages) if m["role"] == "user"),
            None
        )
        if last_user_msg:
            all_probs = get_all_probabilities(model, vectorizer, last_user_msg)
            sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)

            for cat, prob in sorted_probs:
                color = CATEGORY_COLORS.get(cat, "#6366f1")
                pct   = int(prob * 100)
                st.markdown(f"""
                <div style="margin-bottom:0.8rem;">
                    <div style="display:flex;justify-content:space-between;font-size:0.82rem;color:#cbd5e1;margin-bottom:3px;">
                        <span>#{cat}</span><span style="color:{color};font-weight:600;">{pct}%</span>
                    </div>
                    <div style="background:rgba(255,255,255,0.06);border-radius:6px;height:8px;overflow:hidden;">
                        <div style="width:{pct}%;height:100%;background:{color};border-radius:6px;transition:width 0.4s;"></div>
                    </div>
                </div>""", unsafe_allow_html=True)
    else:
        st.info("Send a message to see probabilities here.")

    st.markdown("---")
    st.markdown("### 🏷️ Categories")
    for cat, color in CATEGORY_COLORS.items():
        st.markdown(f'<span style="background:{color}22;color:{color};padding:3px 10px;border-radius:20px;font-size:0.8rem;font-weight:600;display:inline-block;margin:3px;">#{cat}</span>', unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.total_queries = 0
        st.session_state.categories_hit = set()
        st.rerun()
