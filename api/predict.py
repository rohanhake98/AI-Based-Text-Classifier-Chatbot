import json
import os
import sys
from http.server import BaseHTTPRequestHandler

# ---------------------------------------------------------------------------
# Path setup – resolve model files relative to THIS file so that Vercel's
# serverless sandbox can find them regardless of working directory.
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.join(os.path.dirname(__file__), "..")

try:
    import joblib
    import numpy as np

    _model_path = os.path.join(ROOT_DIR, "model.pkl")
    _vect_path  = os.path.join(ROOT_DIR, "vectorizer.pkl")

    _model      = joblib.load(_model_path)
    _vectorizer = joblib.load(_vect_path)
    _load_error = None
except Exception as exc:
    _model      = None
    _vectorizer = None
    _load_error = str(exc)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RESPONSES = {
    "greeting":    "Hi there! How can I help you today? 👋",
    "goodbye":     "Goodbye! Have a great day! 👋",
    "programming": "Python is a versatile language. Scikit-learn is great for ML! 🐍",
    "help":        "I can help with Python, ML questions, or just have a chat. Try me! 🤝",
    "identity":    "I'm an AI-powered chatbot built with Python & scikit-learn. 🤖",
    "humor":       "Why did the programmer quit his job? Because he didn't get arrays (a raise)! 😄",
    "status":      "I'm doing great, thanks for asking! How about you? 😊",
}
DEFAULT_RESPONSE     = "Sorry, I didn't quite understand that. Try rephrasing! 🤔"
CONFIDENCE_THRESHOLD = 0.30


# ---------------------------------------------------------------------------
# CORS helper
# ---------------------------------------------------------------------------
def _send_cors_headers(handler: "BaseHTTPRequestHandler") -> None:
    handler.send_header("Access-Control-Allow-Origin",  "*")
    handler.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")


# ---------------------------------------------------------------------------
# Vercel Python runtime entry-point
# ---------------------------------------------------------------------------
class handler(BaseHTTPRequestHandler):
    """Vercel serverless handler – handles OPTIONS (preflight) and POST."""

    # ── OPTIONS ─────────────────────────────────────────────────────────────
    def do_OPTIONS(self) -> None:
        self.send_response(200)
        _send_cors_headers(self)
        self.end_headers()

    # ── POST ────────────────────────────────────────────────────────────────
    def do_POST(self) -> None:
        # ── Read body ──
        try:
            length = int(self.headers.get("Content-Length", 0))
            body   = json.loads(self.rfile.read(length))
            text   = str(body.get("text", "")).strip()
        except Exception as exc:
            self._respond(400, {"error": f"Invalid request body: {exc}"})
            return

        if not text:
            self._respond(400, {"error": "Field 'text' is required and must be non-empty."})
            return

        # ── Model not loaded ──
        if _model is None or _vectorizer is None:
            self._respond(500, {"error": f"Model could not be loaded: {_load_error}"})
            return

        # ── Inference ──
        try:
            vec       = _vectorizer.transform([text])
            probs     = _model.predict_proba(vec)[0]
            idx       = int(np.argmax(probs))
            conf      = float(probs[idx])
            raw_label = str(_model.classes_[idx])
            all_probs = {
                str(cls): round(float(p), 4)
                for cls, p in zip(_model.classes_, probs)
            }

            if conf < CONFIDENCE_THRESHOLD:
                label    = "unknown"
                response = DEFAULT_RESPONSE
            else:
                label    = raw_label
                response = RESPONSES.get(label, DEFAULT_RESPONSE)

            self._respond(200, {
                "label":      label,
                "raw_label":  raw_label,
                "confidence": round(conf, 4),
                "response":   response,
                "all_probs":  all_probs,
            })

        except Exception as exc:
            self._respond(500, {"error": f"Inference failed: {exc}"})

    # ── Helper ──────────────────────────────────────────────────────────────
    def _respond(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type",   "application/json")
        self.send_header("Content-Length", str(len(body)))
        _send_cors_headers(self)
        self.end_headers()
        self.wfile.write(body)

    # Silence default request logging to keep Vercel logs clean
    def log_message(self, fmt: str, *args) -> None:  # type: ignore[override]
        pass
