"""
EdgeCase – AI Content Authenticity Verifier
============================================
Flask backend exposing two analysis endpoints:
  POST /analyze-text   – heuristic NLP scoring
  POST /analyze-image  – image forensics scoring

Run with:
    python main.py
    # or for production:
    flask --app main run --host 0.0.0.0 --port 8000

Dependencies (all pre-installed):
    Flask==3.1.2
    Pillow==12.1.1
"""

from __future__ import annotations

import io
import math
import re
import string
from collections import Counter
from functools import wraps

from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError

# ─────────────────────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit


# ─────────────────────────────────────────────────────────────────────────────
# CORS – allow all origins (mirrors the original FastAPI middleware)
# ─────────────────────────────────────────────────────────────────────────────

@app.after_request
def apply_cors(response):
    """Attach CORS headers to every response."""
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/analyze-text", methods=["OPTIONS"])
@app.route("/analyze-image", methods=["OPTIONS"])
@app.route("/health", methods=["OPTIONS"])
def handle_preflight():
    """Respond to CORS preflight requests."""
    return "", 204


# ─────────────────────────────────────────────────────────────────────────────
# Error helpers
# ─────────────────────────────────────────────────────────────────────────────

def error(message: str, status: int):
    """Return a JSON error response."""
    return jsonify({"error": message}), status


def require_json(f):
    """Decorator: reject requests that aren't JSON."""
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not request.is_json:
            return error("Request Content-Type must be application/json", 415)
        return f(*args, **kwargs)
    return wrapper


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> int:
    """Clamp a float to [lo, hi] and return as int."""
    return int(round(max(lo, min(hi, value))))


# ═════════════════════════════════════════════════════════════════════════════
#  TEXT ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

def _split_sentences(text: str) -> list[str]:
    """
    Split text into sentences.
    Requires sentence-ending punctuation followed by whitespace + capital letter
    to avoid splitting on abbreviations (Mr., Dr., etc.).
    """
    raw = re.split(r'(?<=[.!?])\s+(?=[A-Z"\'\(])', text)
    return [s.strip() for s in raw if s.strip()]


def _split_words(text: str) -> list[str]:
    """Lowercase word tokens, stripping punctuation."""
    return re.findall(r"\b[a-zA-Z']+\b", text.lower())


def compute_text_features(text: str) -> dict[str, float]:
    """
    Extract heuristic signals from raw text.

    Returns a dict of named floats. Each feature is documented with
    the direction that suggests AI generation.

    avg_sent_len       → AI sweet-spot: 15–25 words
    sent_len_variance  → Low variance = AI-like uniformity
    lexical_diversity  → Low unique/total ratio = more AI-like
    repetition_ratio   → Higher repeated tokens = more AI-like
    punctuation_density→ AI clusters in 0.03–0.07 range
    avg_word_len       → AI favours formal vocab (5.0–6.5 chars)
    """
    sentences   = _split_sentences(text)
    words       = _split_words(text)
    chars       = len(text)
    n_sentences = max(len(sentences), 1)
    n_words     = max(len(words), 1)

    # Sentence length stats
    sent_lengths = [len(_split_words(s)) for s in sentences]
    avg_sent_len = sum(sent_lengths) / n_sentences
    variance = (
        sum((l - avg_sent_len) ** 2 for l in sent_lengths) / n_sentences
        if n_sentences > 1 else 0.0
    )

    # Vocabulary metrics
    unique_words      = len(set(words))
    lexical_diversity = unique_words / n_words
    freq              = Counter(words)
    repeated_tokens   = sum(1 for _, c in freq.items() if c > 2)
    repetition_ratio  = repeated_tokens / unique_words if unique_words else 0.0

    # Surface metrics
    punct_count         = sum(1 for ch in text if ch in string.punctuation)
    punctuation_density = punct_count / chars if chars else 0.0
    avg_word_len        = sum(len(w) for w in words) / n_words

    return {
        "avg_sent_len":        avg_sent_len,
        "sent_len_variance":   variance,
        "lexical_diversity":   lexical_diversity,
        "repetition_ratio":    repetition_ratio,
        "punctuation_density": punctuation_density,
        "avg_word_len":        avg_word_len,
        "n_words":             float(n_words),
        "n_sentences":         float(n_sentences),
    }


def score_text_features(f: dict[str, float]) -> tuple[int, int, list[str]]:
    """
    Convert raw features into a weighted AI-probability (0–100),
    confidence (0–100), and a list of risk tags.

    Each sub-score is normalised to [0, 1] where 1 = very AI-like.
    Weights are empirically chosen to reflect signal reliability.
    """
    risk_tags: list[str] = []

    # 1. Sentence length — AI sweet-spot: ~20 words, scores linearly off it
    asl = f["avg_sent_len"]
    sent_len_score = (
        1.0 - abs(asl - 20) / 10.0 if 10 <= asl <= 30
        else max(0.0, 1.0 - abs(asl - 20) / 20.0)
    )
    if sent_len_score > 0.65:
        risk_tags.append("Uniform sentence length")

    # 2. Variance — low = AI. Human text: σ² often 30–200+; AI: 5–40
    variance_score = min(1.0, max(0.0, 1.0 - f["sent_len_variance"] / 80.0))
    if variance_score > 0.6:
        risk_tags.append("Low sentence variance")

    # 3. Lexical diversity — low = AI. Human: 0.5–0.75; AI: 0.35–0.60
    diversity_score = min(1.0, max(0.0, 1.0 - (f["lexical_diversity"] - 0.30) / 0.50))
    if diversity_score > 0.55:
        risk_tags.append("Low lexical diversity")

    # 4. Repetition — higher = more AI. Scaled to 0–1 up to 0.35
    repetition_score = min(1.0, f["repetition_ratio"] / 0.35)
    if repetition_score > 0.5:
        risk_tags.append("Repetitive phrasing")

    # 5. Punctuation density — AI sweet-spot 0.03–0.07
    pd = f["punctuation_density"]
    if 0.03 <= pd <= 0.07:
        punct_score = 0.8
    elif pd < 0.03:
        punct_score = pd / 0.03 * 0.8
    else:
        punct_score = max(0.0, 0.8 - (pd - 0.07) / 0.05)
    if punct_score > 0.6:
        risk_tags.append("Moderate punctuation density")

    # 6. Word length — AI favours formal words: 5.0–6.5 chars avg
    awl = f["avg_word_len"]
    if 4.8 <= awl <= 6.8:
        word_len_score = max(0.0, min(1.0, 1.0 - abs(awl - 5.8) / 1.0))
    else:
        word_len_score = max(0.0, 1.0 - abs(awl - 5.8) / 2.5)
    if word_len_score > 0.65:
        risk_tags.append("Formal vocabulary register")

    # Weighted sum — weights sum to 1.0
    raw_score = (
        0.15 * sent_len_score   +
        0.25 * variance_score   +   # strongest single signal
        0.20 * diversity_score  +
        0.18 * repetition_score +
        0.10 * punct_score      +
        0.12 * word_len_score
    )
    probability = clamp(raw_score * 100)

    # Confidence scales with text length and signal agreement
    length_factor    = min(1.0, f["n_words"] / 500.0)
    scores_list      = [sent_len_score, variance_score, diversity_score,
                        repetition_score, punct_score, word_len_score]
    decisive         = sum(1 for s in scores_list if s > 0.65 or s < 0.20)
    agreement_factor = decisive / len(scores_list)
    confidence       = clamp((0.45 + 0.35 * length_factor + 0.20 * agreement_factor) * 100)

    return probability, confidence, risk_tags


def build_text_explanation(
    probability: int,
    confidence:  int,
    features:    dict[str, float],
    risk_tags:   list[str],
) -> str:
    """Compose a human-readable explanation from computed features."""
    verdict = (
        "significant" if probability >= 70
        else "moderate" if probability >= 40
        else "minimal"
    )
    base = (
        f"Analysis detected {verdict} markers consistent with AI generation "
        f"(probability {probability}%, confidence {confidence}%). "
        f"Key metrics: average sentence length {features['avg_sent_len']:.1f} words "
        f"(σ² = {features['sent_len_variance']:.1f}), "
        f"lexical diversity {features['lexical_diversity']:.2f}, "
        f"repetition ratio {features['repetition_ratio']:.2f}, "
        f"punctuation density {features['punctuation_density']:.3f}. "
    )
    if probability >= 70:
        detail = (
            "The text exhibits low variance in sentence structure and limited "
            "lexical irregularity — both characteristic of autoregressive language "
            "model output. Vocabulary register is formal and consistent throughout."
        )
    elif probability >= 40:
        detail = (
            "Mixed signals detected. Some patterns align with AI generation "
            "(uniform phrasing, moderate vocabulary breadth) while others suggest "
            "human authorship (natural length variation, idiomatic constructions)."
        )
    else:
        detail = (
            "The text shows irregular sentence structure, varied vocabulary, and "
            "natural stylistic inconsistencies consistent with human composition."
        )
    return base + detail


# ── Endpoint ─────────────────────────────────────────────────────────────────

@app.route("/analyze-text", methods=["POST"])
@require_json
def analyze_text():
    """
    Analyse a text string for AI-generation likelihood.

    Request  (JSON):  { "text": "..." }
    Response (JSON):  { probability, confidence, explanation, riskTags }
    """
    body = request.get_json(silent=True)

    if body is None:
        return error("Invalid or missing JSON body.", 400)

    text = body.get("text", "")

    if not isinstance(text, str):
        return error("Field 'text' must be a string.", 422)

    text = text.strip()

    if not text:
        return error("Field 'text' must not be empty.", 422)

    if len(text) < 20:
        return error("Field 'text' must be at least 20 characters for meaningful analysis.", 422)

    try:
        features              = compute_text_features(text)
        probability, confidence, risk_tags = score_text_features(features)
        explanation           = build_text_explanation(
            probability, confidence, features, risk_tags
        )
        if not risk_tags:
            risk_tags = ["No dominant AI signals detected"]

        return jsonify({
            "probability": probability,
            "confidence":  confidence,
            "explanation": explanation,
            "riskTags":    risk_tags,
        })

    except Exception:
        return error("Text analysis failed unexpectedly.", 500)


# ═════════════════════════════════════════════════════════════════════════════
#  IMAGE ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

ALLOWED_IMAGE_TYPES = {
    "image/jpeg", "image/jpg", "image/png",
    "image/webp", "image/bmp", "image/tiff",
}


def extract_exif_presence(image: Image.Image) -> bool:
    """
    Return True if the image carries EXIF metadata.
    Real cameras always write EXIF. AI-generated images and
    post-processed fakes usually have none.
    """
    try:
        exif_data = image._getexif()   # type: ignore[attr-defined]
        return bool(exif_data)
    except (AttributeError, Exception):
        return False


def compute_color_distribution_score(image: Image.Image) -> float:
    """
    Score the colour histogram for AI-like characteristics.

    Strategy:
      • Compute per-channel Shannon entropy — low entropy = few colours used.
      • Measure histogram clipping (pixels piled at 0–10 or 245–255).
      • Diffusion model outputs often over-saturate and clip highlights/shadows.

    Returns [0, 1] where 1 = highly AI-like.
    """
    rgb = image.convert("RGB")
    rgb.thumbnail((512, 512), Image.LANCZOS)
    channel_scores: list[float] = []

    for channel in rgb.split():
        hist  = channel.histogram()          # 256 ints
        total = sum(hist)
        if total == 0:
            channel_scores.append(0.5)
            continue

        # Shannon entropy
        probs   = [h / total for h in hist if h > 0]
        entropy = -sum(p * math.log2(p) for p in probs)

        # Clipping: pixels in extreme bins
        clipped    = sum(hist[:11]) + sum(hist[245:])
        clip_ratio = clipped / total

        entropy_score = max(0.0, 1.0 - entropy / 7.5)
        clip_score    = min(1.0, clip_ratio / 0.20)
        channel_scores.append(0.55 * entropy_score + 0.45 * clip_score)

    return sum(channel_scores) / len(channel_scores) if channel_scores else 0.5


def compute_edge_density(image: Image.Image) -> float:
    """
    Approximate edge density using a manual Sobel-style gradient.

    Works entirely with Pillow's pixel access — no cv2 required.
    Each pixel's gradient magnitude is estimated from its horizontal
    and vertical neighbours. Pixels above threshold = edges.

    AI images: tend toward unnaturally smooth (<0.06) or uniformly
    over-sharpened (>0.28) edge patterns.

    Returns [0, 1] where 1 = AI-like.
    """
    gray = image.convert("L")
    gray.thumbnail((256, 256), Image.LANCZOS)
    width, height = gray.size

    if width < 3 or height < 3:
        return 0.5

    pixels      = gray.load()
    edge_count  = 0
    total_pixels = 0

    for y in range(1, height - 1):
        for x in range(1, width - 1):
            dx        = int(pixels[x + 1, y]) - int(pixels[x - 1, y])  # type: ignore
            dy        = int(pixels[x, y + 1]) - int(pixels[x, y - 1])  # type: ignore
            magnitude = math.sqrt(dx * dx + dy * dy)
            if magnitude > 30:
                edge_count += 1
            total_pixels += 1

    if total_pixels == 0:
        return 0.5

    density = edge_count / total_pixels

    # Map edge density to AI-likelihood score
    if density < 0.06:   return 0.80   # too smooth → AI
    elif density < 0.10: return 0.60
    elif density < 0.22: return 0.30   # healthy mid-range → real photo
    elif density < 0.28: return 0.45
    else:                return 0.65   # over-sharpened → AI


def compute_resolution_score(image: Image.Image) -> float:
    """
    Score resolution for AI-typical dimensions.

    AI models output power-of-2 sizes (512, 768, 1024…).
    Real camera sensors have irregular dimensions (e.g. 4032×3024).

    Returns [0, 1] where 1 = very AI-like.
    """
    w, h           = image.size
    ai_multiples   = [64, 128, 256, 512, 768, 1024]
    w_is_ai        = any(w % m == 0 for m in ai_multiples)
    h_is_ai        = any(h % m == 0 for m in ai_multiples)

    if w * h < 128 * 128:
        return 0.40      # too small to judge

    if w_is_ai and h_is_ai:  return 0.75
    if w_is_ai or h_is_ai:   return 0.45
    return 0.20


def score_image_features(
    color_score:      float,
    edge_score:       float,
    resolution_score: float,
    has_exif:         bool,
    image:            Image.Image,
) -> tuple[int, int, list[str]]:
    """
    Combine per-feature scores into probability, confidence, and risk tags.
    """
    risk_tags: list[str] = []

    # EXIF absence is the single most reliable signal
    exif_score = 0.0 if has_exif else 0.80
    risk_tags.append("No EXIF metadata" if not has_exif else "EXIF metadata present")

    if color_score > 0.55:
        risk_tags.append("Unusual colour distribution")
    if color_score > 0.70:
        risk_tags.append("Histogram clipping detected")
    if edge_score > 0.60:
        risk_tags.append("Abnormal edge density")
    if edge_score < 0.25:
        risk_tags.append("Natural edge distribution")
    if resolution_score > 0.65:
        risk_tags.append("AI-typical image dimensions")

    raw_score = (
        0.35 * exif_score        +
        0.25 * color_score       +
        0.22 * edge_score        +
        0.18 * resolution_score
    )
    probability = clamp(raw_score * 100)

    # Confidence from decisive signal count + image size
    decisive = sum([
        exif_score > 0.6,
        color_score > 0.55 or color_score < 0.25,
        edge_score  > 0.55 or edge_score  < 0.25,
        resolution_score > 0.6 or resolution_score < 0.25,
    ])
    area         = image.width * image.height
    size_bonus   = min(0.15, area / (1024 * 1024) * 0.15)
    raw_conf     = min(1.0, 0.40 + (decisive / 4) * 0.45 + size_bonus)
    confidence   = clamp(raw_conf * 100)

    return probability, confidence, risk_tags


def build_image_explanation(
    probability:      int,
    confidence:       int,
    has_exif:         bool,
    color_score:      float,
    edge_score:       float,
    resolution_score: float,
    image:            Image.Image,
) -> str:
    """Compose a human-readable explanation for the image analysis result."""
    w, h    = image.size
    fmt     = image.format or "unknown"
    verdict = "strong" if probability >= 70 else "moderate" if probability >= 40 else "weak"

    base = (
        f"Image forensics complete. {verdict.capitalize()} AI-generation indicators "
        f"detected (probability {probability}%, confidence {confidence}%). "
        f"Source: {w}×{h}px, {fmt}. "
        f"EXIF: {'present' if has_exif else 'absent — possible stripping or synthetic origin'}. "
        f"Colour distribution score: {color_score:.2f}. "
        f"Edge density score: {edge_score:.2f}. "
        f"Resolution profile score: {resolution_score:.2f}. "
    )
    if probability >= 70:
        detail = (
            "The combination of missing EXIF data, atypical histogram profile, and "
            "dimension characteristics consistent with AI model output sizes suggests "
            "this image was likely synthetically generated."
        )
    elif probability >= 40:
        detail = (
            "Some indicators align with AI-generated imagery while others are inconclusive. "
            "Manual review is recommended."
        )
    else:
        detail = (
            "Image characteristics are broadly consistent with a real photograph: "
            "natural colour distribution, expected edge patterns, and "
            f"{'EXIF data present' if has_exif else 'minor anomalies noted'}."
        )
    return base + detail


# ── Endpoint ─────────────────────────────────────────────────────────────────

@app.route("/analyze-image", methods=["POST"])
def analyze_image():
    """
    Analyse an uploaded image for AI-generation likelihood.

    Request:  multipart/form-data with a 'file' field.
    Response: { probability, confidence, explanation, riskTags }
    """
    if "file" not in request.files:
        return error("No file field in request. Send multipart/form-data with key 'file'.", 422)

    file = request.files["file"]

    if file.filename == "":
        return error("No file selected.", 422)

    # MIME type check
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_IMAGE_TYPES:
        return error(
            f"Unsupported media type '{content_type}'. "
            f"Accepted: {', '.join(sorted(ALLOWED_IMAGE_TYPES))}",
            415,
        )

    raw_bytes = file.read()

    if len(raw_bytes) == 0:
        return error("Uploaded file is empty.", 422)

    # Open with Pillow
    try:
        image = Image.open(io.BytesIO(raw_bytes))
        image.load()   # force full decode to catch corrupt files early
    except UnidentifiedImageError:
        return error(
            "Could not identify image format. "
            "Please upload a valid PNG, JPEG, or WEBP file.",
            422,
        )
    except Exception as exc:
        return error(f"Image could not be processed: {exc}", 422)

    # Feature extraction
    try:
        has_exif         = extract_exif_presence(image)
        color_score      = compute_color_distribution_score(image)
        edge_score       = compute_edge_density(image)
        resolution_score = compute_resolution_score(image)
    except Exception:
        return error("Feature extraction failed during image analysis.", 500)

    probability, confidence, risk_tags = score_image_features(
        color_score, edge_score, resolution_score, has_exif, image
    )
    explanation = build_image_explanation(
        probability, confidence, has_exif,
        color_score, edge_score, resolution_score, image,
    )

    return jsonify({
        "probability": probability,
        "confidence":  confidence,
        "explanation": explanation,
        "riskTags":    risk_tags,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health_check():
    """Liveness probe."""
    return jsonify({"status": "ok", "service": "EdgeCase API v1.0.0"})


# ─────────────────────────────────────────────────────────────────────────────
# 413 handler (file too large — caught by Flask before the route runs)
# ─────────────────────────────────────────────────────────────────────────────

@app.errorhandler(413)
def request_entity_too_large(e):
    return error("File too large. Maximum upload size is 10 MB.", 413)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("EdgeCase API starting on http://0.0.0.0:8000")
    app.run(host="0.0.0.0", port=8000, debug=True)