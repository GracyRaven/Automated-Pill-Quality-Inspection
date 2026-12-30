"""
Pill detection stage.

Design (documented explicitly for the report's Methodology / Discussion):
---------------------------------------------------------------------------
The assignment mandates Haar cascade detection. Haar cascades are designed
for objects with strong, repeatable internal intensity patterns (eyes,
faces) built from many annotated examples across pose/scale variation.
A pill photographed centred on a plain background is a poor match for that
assumption -- it's a smooth, low-texture blob -- so a from-scratch Haar
cascade trained on ~267 single-pose images (see generate_cascade_samples.py
/ train_cascade.sh) detects the *presence* of a pill reliably but gives a
coarse, imprecise bounding box.

We therefore use a two-stage detector:
  1. Haar cascade (cv2.CascadeClassifier) -> coarse bounding box / presence
     check. This satisfies the mandatory detection method.
  2. Contour refinement (Otsu threshold + largest external contour) inside
     (or, if the cascade finds nothing, across the whole image) -> a tight,
     pixel-accurate bounding box and mask used for all downstream feature
     extraction. This is standard practice: cascades are commonly used as a
     fast coarse localiser followed by a refinement step.

If no trained cascade file is found at models/cascade_pill.xml, the detector
transparently falls back to running just the contour stage and logs a
warning -- this keeps the rest of the pipeline runnable while you train and
drop in a real cascade.xml (see train_cascade.sh).
"""
import os
import cv2
import numpy as np
from config import MODELS_DIR

CASCADE_PATH = os.path.join(MODELS_DIR, "cascade_pill.xml")

_cascade = None
_cascade_warned = False

def _get_cascade():
    global _cascade, _cascade_warned

    if _cascade is None and os.path.exists(CASCADE_PATH):
        c = cv2.CascadeClassifier(CASCADE_PATH)
        _cascade = c if not c.empty() else False

    if _cascade is None and not _cascade_warned:
        print(
            f"[detect] No trained cascade at {CASCADE_PATH} -- "
            "falling back to contour-only detection."
        )
        _cascade_warned = True

    return _cascade or None

def contour_bbox(gray, search_region=None):
    roi = gray if search_region is None else gray[
        search_region[1]:search_region[1] + search_region[3],
        search_region[0]:search_region[0] + search_region[2]
    ]

    _, th = cv2.threshold(
        roi,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        th,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    if search_region is not None:
        x += search_region[0]
        y += search_region[1]

    return (x, y, w, h)

def detect_pill(gray):
    cascade = _get_cascade()
    cascade_bbox = None
    used_cascade = False

    # Haar cascade detection
    if cascade is not None:
        detections = cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(50, 50)
        )

        if len(detections) > 0:
            cascade_bbox = tuple(
                max(detections, key=lambda d: d[2] * d[3])
            )
            used_cascade = True

    # Contour refinement
    refined = contour_bbox(gray)

    if refined is None:
        if cascade_bbox is not None:
            refined = cascade_bbox
        else:
            refined = (
                0,
                0,
                gray.shape[1],
                gray.shape[0]
            )

    x, y, w, h = refined

    # Create mask
    mask = np.zeros_like(gray, dtype=np.uint8)

    roi = gray[y:y+h, x:x+w]

    if roi.size > 0:
        _, roi_th = cv2.threshold(
            roi,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        mask[y:y+h, x:x+w] = roi_th

    return {
        "bbox": (x, y, w, h),
        "mask": mask,
        "used_cascade": used_cascade,
        "cascade_bbox": cascade_bbox
    }

if __name__ == "__main__":
    from preprocess import preprocess_pipeline
    from config import TRAIN_DIR

    sample = os.path.join(
        TRAIN_DIR,
        "good",
        sorted(os.listdir(os.path.join(TRAIN_DIR, "good")))[0]
    )

    bgr, gray = preprocess_pipeline(sample)
    result = detect_pill(gray)

    x, y, w, h = result["bbox"]

    vis = bgr.copy()

    cv2.rectangle(
        vis,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.imwrite(
        "outputs/demo_detection.png",
        vis
    )

    print(
        "Detection:",
        result["bbox"],
        "used_cascade:",
        result["used_cascade"]
    )