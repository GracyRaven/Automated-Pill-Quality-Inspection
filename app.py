import os
import sys
import cv2
import joblib
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from preprocess import resize, to_gray, apply_clahe, denoise
from detect import detect_pill
from features import extract_features, FEATURE_NAMES
from config import MODELS_DIR, IMG_SIZE
from localize import localize_defects, load_reference

st.set_page_config(
    page_title="Industrial Quality Inspection System",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(circle at 10% 0%, rgba(0, 229, 255, 0.08), transparent 28%),
        radial-gradient(circle at 90% 10%, rgba(120, 80, 255, 0.08), transparent 25%),
        linear-gradient(135deg, #05070b 0%, #0a1019 48%, #070a10 100%);
    color: #e8edf3;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b111b 0%, #070a10 100%);
    border-right: 1px solid #1b3145;
}
.main-title {
    font-size: 2.45rem;
    font-weight: 900;
    letter-spacing: 2px;
    line-height: 1.1;
    background: linear-gradient(90deg, #00e5ff, #7c6cff, #00e5ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.subtitle {
    color: #8494a7;
    font-size: 0.82rem;
    letter-spacing: 1.8px;
    margin-top: 8px;
    margin-bottom: 24px;
}
.section-header {
    color: #00e5ff;
    font-size: 0.95rem;
    font-weight: 800;
    letter-spacing: 1.5px;
    border-left: 3px solid #00e5ff;
    padding-left: 10px;
    margin: 24px 0 12px 0;
}
.top-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: rgba(13, 22, 34, 0.8);
    border: 1px solid #20384d;
    border-radius: 12px;
    padding: 12px 18px;
    margin-bottom: 18px;
}
.top-item {
    color: #8fa2b5;
    font-size: 0.75rem;
    letter-spacing: 1px;
}
.top-value {
    color: #dce8f2;
    font-weight: 700;
}
.online {
    color: #00e676;
    font-weight: 800;
    text-shadow: 0 0 10px rgba(0, 230, 118, 0.8);
}
.status-card {
    border-radius: 18px;
    padding: 28px;
    text-align: center;
    margin: 18px 0 24px 0;
    position: relative;
    overflow: hidden;
}
.status-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: -100%;
    width: 50%;
    height: 2px;
    background: #00e5ff;
    animation: scan 3s linear infinite;
}
@keyframes scan {
    0% { left: -100%; }
    100% { left: 200%; }
}
.status-good {
    border: 1px solid #00e676;
    background: linear-gradient(135deg, rgba(0, 230, 118, 0.12), rgba(0, 70, 40, 0.16));
    box-shadow: 0 0 30px rgba(0, 230, 118, 0.16);
}
.status-bad {
    border: 1px solid #ff4569;
    background: linear-gradient(135deg, rgba(255, 69, 105, 0.12), rgba(80, 10, 25, 0.16));
    box-shadow: 0 0 30px rgba(255, 69, 105, 0.16);
}
.status-title {
    font-size: 2rem;
    font-weight: 900;
    letter-spacing: 2px;
}
.status-subtitle {
    color: #a8b7c6;
    margin-top: 10px;
    font-size: 0.9rem;
    letter-spacing: 0.5px;
}
.metric-card {
    background: linear-gradient(145deg, rgba(19, 30, 44, 0.95), rgba(9, 15, 24, 0.95));
    border: 1px solid #263e54;
    border-radius: 15px;
    padding: 18px;
    min-height: 112px;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.03), 0 8px 24px rgba(0,0,0,0.18);
}
.metric-label {
    color: #71869b;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 1.3px;
}
.metric-value {
    color: #edf4fa;
    font-size: 1.55rem;
    font-weight: 800;
    margin-top: 10px;
    word-break: break-word;
}
.pipeline {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    background: rgba(10, 18, 28, 0.8);
    border: 1px solid #20384d;
    border-radius: 14px;
    padding: 18px;
    margin-top: 15px;
    overflow-x: auto;
}
.pipeline-step {
    min-width: 125px;
    text-align: center;
    color: #8fa2b5;
    font-size: 0.68rem;
    letter-spacing: 0.8px;
}
.pipeline-step span {
    display: block;
    color: #00e5ff;
    font-size: 1.2rem;
    margin-bottom: 6px;
}
.pipeline-arrow {
    color: #40576d;
    font-size: 1.2rem;
}
.system-panel {
    background: rgba(12, 20, 31, 0.8);
    border: 1px solid #20384d;
    border-radius: 14px;
    padding: 18px;
    margin-top: 12px;
}
.system-line {
    display: flex;
    justify-content: space-between;
    border-bottom: 1px solid rgba(90, 120, 145, 0.15);
    padding: 10px 0;
    font-size: 0.82rem;
}
.system-line:last-child {
    border-bottom: none;
}
.system-label {
    color: #8294a6;
}
.system-value {
    color: #dce8f2;
    font-weight: 700;
}
[data-testid="stFileUploader"] {
    background: rgba(12, 20, 31, 0.85);
    border: 1px dashed #31516b;
    border-radius: 15px;
    padding: 12px;
}
[data-testid="stExpander"] {
    background: rgba(12, 20, 31, 0.78);
    border: 1px solid #263e54;
    border-radius: 12px;
}
div[data-baseweb="slider"] {
    margin-top: 8px;
}
#MainMenu {
    visibility: hidden;
}
footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🏭 INDUSTRIAL QUALITY INSPECTION SYSTEM</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">💊 AUTOMATED PILL INSPECTION • COMPUTER VISION • MACHINE LEARNING • DEFECT DETECTION</div>', unsafe_allow_html=True)

st.markdown("""
<div class="top-bar">
    <div class="top-item">SYSTEM <span class="top-value">IQIS-01</span></div>
    <div class="top-item">MODE <span class="top-value">AUTOMATED INSPECTION</span></div>
    <div class="top-item">VISION ENGINE <span class="online">● ONLINE</span></div>
    <div class="top-item">STATUS <span class="online">● OPERATIONAL</span></div>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    models = {}
    for name in ("binary", "multiclass"):
        path = os.path.join(MODELS_DIR, f"classifier_{name}.joblib")
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models

@st.cache_resource
def get_cached_reference():
    try:
        return load_reference()
    except Exception as e:
        st.sidebar.warning(f"Could not load reference image: {e}")
        return None

models = load_models()
_reference_image = get_cached_reference()

if not models:
    st.error("No trained models found. Run `python src/train_classifier.py` first.")
    st.stop()

CLASS_COLORS = {
    "good": (0, 255, 0),
    "crack": (0, 0, 255),
    "contamination": (0, 140, 255),
    "scratch": (0, 255, 255),
    "faulty_imprint": (255, 0, 255),
    "color": (255, 0, 0),
    "combined": (0, 0, 128),
    "pill_type": (128, 128, 0),
}
DEFAULT_COLOR = (0, 255, 0)

def align_pill_to_reference(target_gray, target_mask, reference_gray):
    if reference_gray is None:
        return target_gray, target_mask
    try:
        M_target = cv2.moments(target_mask)
        if M_target["m00"] == 0:
            return target_gray, target_mask
        cX_t = int(M_target["m10"] / M_target["m00"])
        cY_t = int(M_target["m01"] / M_target["m00"])
        _, ref_thresh = cv2.threshold(reference_gray, 10, 255, cv2.THRESH_BINARY)
        M_ref = cv2.moments(ref_thresh)
        if M_ref["m00"] == 0:
            return target_gray, target_mask
        cX_r = int(M_ref["m10"] / M_ref["m00"])
        cY_r = int(M_ref["m01"] / M_ref["m00"])
        shift_x = cX_r - cX_t
        shift_y = cY_r - cY_t
        rows, cols = target_gray.shape
        translation_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        aligned_gray = cv2.warpAffine(target_gray, translation_matrix, (cols, rows))
        aligned_mask = cv2.warpAffine(target_mask, translation_matrix, (cols, rows))
        return aligned_gray, aligned_mask
    except Exception:
        return target_gray, target_mask

st.sidebar.markdown("## 🏭 INSPECTION CONTROL")
st.sidebar.markdown("---")
good_threshold = st.sidebar.slider(
    "Minimum quality confidence",
    min_value=0.50,
    max_value=1.00,
    value=0.80,
    step=0.05,
    help="Pills below this GOOD confidence threshold are rejected."
)
st.sidebar.markdown("---")
st.sidebar.markdown("### SYSTEM COMPONENTS")
st.sidebar.success("● ML CLASSIFICATION ENGINE ONLINE")
st.sidebar.success("● COMPUTER VISION ENGINE ONLINE")
if _reference_image is not None:
    st.sidebar.success("● REFERENCE STANDARD LOADED")
else:
    st.sidebar.warning("● REFERENCE STANDARD NOT FOUND")

st.markdown('<div class="section-header">◈ INSPECTION WORKFLOW</div>', unsafe_allow_html=True)
st.markdown("""
<div class="pipeline">
    <div class="pipeline-step"><span>01</span>IMAGE INPUT</div>
    <div class="pipeline-arrow">→</div>
    <div class="pipeline-step"><span>02</span>PREPROCESSING</div>
    <div class="pipeline-arrow">→</div>
    <div class="pipeline-step"><span>03</span>PILL DETECTION</div>
    <div class="pipeline-arrow">→</div>
    <div class="pipeline-step"><span>04</span>FEATURE ANALYSIS</div>
    <div class="pipeline-arrow">→</div>
    <div class="pipeline-step"><span>05</span>ML CLASSIFICATION</div>
    <div class="pipeline-arrow">→</div>
    <div class="pipeline-step"><span>06</span>QUALITY DECISION</div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-header">◈ INSPECTION SAMPLE INPUT</div>', unsafe_allow_html=True)
uploaded = st.file_uploader("Upload a pill image for automated inspection", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_bgr = resize(img_bgr, IMG_SIZE)
    gray = to_gray(img_bgr)
    gray = apply_clahe(gray)
    gray = denoise(gray)

    with st.spinner("Running industrial inspection sequence..."):
        det = detect_pill(gray)

    if det is None:
        st.error("🛑 INSPECTION FAILURE: No pill could be detected in the uploaded image.")
    else:
        x, y, w, h = det["bbox"]
        vis = img_bgr.copy()
        anomaly_boxes = []

        if _reference_image is not None:
            with st.spinner("Comparing specimen against reference standard..."):
                aligned_gray, aligned_mask = align_pill_to_reference(gray, det["mask"], _reference_image)
                anomaly_boxes, _ = localize_defects(aligned_gray, aligned_mask, reference=_reference_image)

        with st.spinner("Extracting inspection features..."):
            feats = extract_features(img_bgr, gray, det)
            X = np.array([[feats[f] for f in FEATURE_NAMES]])
            bundle = models["binary"]
            X_scaled = bundle["scaler"].transform(X)
            binary_model = bundle["model"]
            classes = list(binary_model.classes_)
            probs = binary_model.predict_proba(X_scaled)[0]
            prob_dict = dict(zip(classes, probs))
            good_conf = prob_dict.get("good", 0.0)

        final_is_good = True
        rejection_reason = ""
        defect_pred = "good"
        display_confidence = good_conf

        if good_conf < good_threshold:
            final_is_good = False
            rejection_reason = f"Quality confidence ({good_conf:.1%}) is below the required inspection threshold."

        if len(anomaly_boxes) > 0 and final_is_good:
            final_is_good = False
            rejection_reason = f"Physical inspection detected {len(anomaly_boxes)} surface or body anomalies."

        if not final_is_good:
            if "multiclass" in models:
                mbundle = models["multiclass"]
                Xm_scaled = mbundle["scaler"].transform(X)
                m_classes = list(mbundle["model"].classes_)
                m_probs = mbundle["model"].predict_proba(Xm_scaled)[0]
                best_m_idx = int(np.argmax(m_probs))
                defect_pred = str(m_classes[best_m_idx]).lower().strip()
                display_confidence = float(m_probs[best_m_idx])
            else:
                defect_pred = "crack"

        box_color = CLASS_COLORS.get(defect_pred, DEFAULT_COLOR)

        cv2.rectangle(vis, (x, y), (x + w, y + h), box_color, 2)

        label_text = f"{defect_pred.upper()} ({display_confidence * 100:.0f}%)"

        cv2.putText(
            vis,
            label_text,
            (x, max(0, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2
        )

        if len(anomaly_boxes) > 0:
            for ax, ay, aw, ah in anomaly_boxes:
                cv2.rectangle(vis, (ax, ay), (ax + aw, ay + ah), box_color, 2)

        st.markdown('<div class="section-header">◈ VISUAL INSPECTION ANALYSIS</div>', unsafe_allow_html=True)

        image_col, info_col = st.columns([1.7, 1])

        with image_col:
            st.image(
                cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
                caption="INSPECTED PILL SPECIMEN",
                width="stretch"
            )

        with info_col:
            if final_is_good:
                st.markdown(
                    f"""
                    <div class="status-card status-good">
                        <div class="status-title">● PASS</div>
                        <div class="status-subtitle">QUALITY ACCEPTED</div>
                        <div class="status-subtitle">CONFIDENCE: {good_conf:.1%}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div class="status-card status-bad">
                        <div class="status-title">● FAIL</div>
                        <div class="status-subtitle">QUALITY REJECTED</div>
                        <div class="status-subtitle">DEFECT: {defect_pred.upper()}</div>
                        <div class="status-subtitle">CONFIDENCE: {display_confidence:.1%}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown(f"""
            <div class="system-panel">
                <div class="system-line">
                    <span class="system-label">INSPECTION STATUS</span>
                    <span class="system-value">{"PASS" if final_is_good else "FAIL"}</span>
                </div>
                <div class="system-line">
                    <span class="system-label">QUALITY CLASS</span>
                    <span class="system-value">{defect_pred.upper()}</span>
                </div>
                <div class="system-line">
                    <span class="system-label">REFERENCE CHECK</span>
                    <span class="system-value">{"ACTIVE" if _reference_image is not None else "INACTIVE"}</span>
                </div>
                <div class="system-line">
                    <span class="system-label">ANOMALY COUNT</span>
                    <span class="system-value">{len(anomaly_boxes)}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        if not final_is_good:
            st.warning(f"**INSPECTION FAILURE REASON:** {rejection_reason}")

        st.markdown('<div class="section-header">◈ INSPECTION TELEMETRY</div>', unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">QUALITY CONFIDENCE</div>
                    <div class="metric-value">{good_conf:.1%}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">DEFECT CATEGORY</div>
                    <div class="metric-value">{defect_pred.upper()}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">ANOMALY DETECTIONS</div>
                    <div class="metric-value">{len(anomaly_boxes)}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col4:
            detection_method = "HAAR + CONTOUR" if det["used_cascade"] else "CONTOUR"
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">DETECTION ENGINE</div>
                    <div class="metric-value">{detection_method}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown('<div class="section-header">◈ SYSTEM DIAGNOSTICS</div>', unsafe_allow_html=True)

        diag_col1, diag_col2, diag_col3 = st.columns(3)

        with diag_col1:
            st.info(f"Quality threshold: {good_threshold:.0%}")

        with diag_col2:
            st.info(f"Reference standard: {'ACTIVE' if _reference_image is not None else 'NOT AVAILABLE'}")

        with diag_col3:
            st.info(f"Model status: {len(models)} model bundles loaded")

        with st.expander("▸ VIEW EXTRACTED INSPECTION FEATURES"):
            st.json({k: round(v, 4) for k, v in feats.items()})
            st.write("Raw Class Probabilities:", prob_dict)

else:
    st.markdown(
        """
        <div class="status-card">
            <div class="status-title">◉ SYSTEM READY</div>
            <div class="status-subtitle">UPLOAD A PILL IMAGE TO BEGIN AUTOMATED INDUSTRIAL QUALITY INSPECTION</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.info("Upload an image of a single pill on a plain background to start the inspection process.")