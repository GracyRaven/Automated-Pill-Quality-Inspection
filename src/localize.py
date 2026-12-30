"""
Classical (non-deep-learning) defect localization.

Approach:
---------
The MVTec pill images in this dataset are consistently posed (same scale,
centering, lighting) - see positives.txt, where every pill's bounding box
sits within a couple pixels of (17, 52, 222, 152) across all 267 samples.
That consistency means a simple pixel-difference approach against a
"reference good pill" is viable without needing alignment/registration:

  1. Build a reference image: the per-pixel MEDIAN of all preprocessed
     "good" training images (median is more robust to outliers/lighting
     flecks than a mean). Computed once, cached to disk.
  2. For a new image: NORMALIZE both the image and reference to the same
     mean/std brightness WITHIN the pill mask before diffing. Without
     this, a photo that's just slightly brighter/darker overall than the
     reference (camera exposure variation, not a real defect) produces a
     diff that's elevated across the WHOLE pill, and Otsu thresholding
     then marks nearly the entire pill as "anomalous" - a box around the
     whole thing instead of the actual defect.
  3. Blur before diffing - suppresses pixel-level sensor/JPEG noise.
  4. Threshold the diff (Otsu) to get a binary "anomaly mask".
  5. Morphological cleanup: open (remove speckle) then dilate (merge
     nearby anomalous pixels into fewer, coherent blobs).
  6. Find contours, filter by area (too small = noise), REJECT boxes that
     cover too much of the pill's total area (too big = almost certainly
     a leftover lighting/registration artifact, not a real localized
     defect - real scratches/cracks/contamination spots are small
     relative to the whole pill). Keep only the top-N largest survivors.

Limitations (be upfront about these in your report):
  - This flags "regions that look different from a typical good pill" -
    it is not defect-type-aware localization. A photography artifact,
    lighting flicker, or unusual-but-harmless marking could register as
    an anomaly just as readily as a real crack/scratch/contamination.
  - It assumes consistent pose/scale like this dataset has. It would not
    generalize well to pills photographed at different angles or scales
    without re-registration.
  - For precise, defect-type-specific pixel masks, a learned segmentation
    model (e.g. U-Net) trained on the dataset's ground_truth/ masks would
    be materially more accurate - this is the classical fallback.
"""
import os
import cv2
import numpy as np

from config import TRAIN_DIR, MODELS_DIR, IMG_SIZE
from preprocess import preprocess_pipeline

REFERENCE_PATH = os.path.join(MODELS_DIR, "reference_good.png")


def build_reference(verbose=True):
    """
    Computes the per-pixel median of all preprocessed 'good' training
    images and saves it to MODELS_DIR/reference_good.png. Run this once
    (or whenever your training data changes) - load_reference() will
    reuse the cached file after that.
    """
    good_dir = os.path.join(TRAIN_DIR, "good")

    files = [
        f for f in sorted(os.listdir(good_dir))
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    ]

    if not files:
        raise RuntimeError(f"No images found in {good_dir}")

    stack = np.zeros((len(files), IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    for i, fname in enumerate(files):
        _, gray = preprocess_pipeline(os.path.join(good_dir, fname))
        stack[i] = gray

    reference = np.median(stack, axis=0).astype(np.uint8)

    cv2.imwrite(REFERENCE_PATH, reference)

    if verbose:
        print(f"Built reference image from {len(files)} 'good' samples -> {REFERENCE_PATH}")

    return reference


def load_reference():
    """Loads the cached reference image, building it first if missing."""
    if not os.path.exists(REFERENCE_PATH):
        print("No cached reference image found - building one now (one-time step)...")
        return build_reference()

    reference = cv2.imread(REFERENCE_PATH, cv2.IMREAD_GRAYSCALE)

    if reference is None:
        print("Cached reference image was unreadable - rebuilding...")
        return build_reference()

    return reference


def _normalize_to_reference(gray, reference, mask_bool):
    """
    Rescales `gray`'s brightness/contrast (within the pill mask) to match
    the reference's mean/std. This removes global exposure/lighting
    differences between photos so the diff step responds to LOCAL
    anomalies (a real defect) rather than an overall brightness shift
    (not a defect - just a different photo).
    """
    gray_f = gray.astype(np.float32)
    reference_f = reference.astype(np.float32)

    gray_pixels = gray_f[mask_bool]
    ref_pixels = reference_f[mask_bool]

    if gray_pixels.size == 0 or ref_pixels.size == 0:
        return gray

    gray_mean, gray_std = gray_pixels.mean(), gray_pixels.std() + 1e-6
    ref_mean, ref_std = ref_pixels.mean(), ref_pixels.std() + 1e-6

    normalized = (gray_f - gray_mean) * (ref_std / gray_std) + ref_mean
    normalized = np.clip(normalized, 0, 255).astype(np.uint8)

    return normalized


def localize_defects(gray, mask, min_area=90, max_area_fraction=0.35,
                      max_regions=4, reference=None, min_diff_threshold=14):
    """
    min_diff_threshold: the minimum Otsu threshold value required to even
        attempt anomaly detection. If Otsu's computed split is below this,
        it means the diff image is essentially flat noise (no genuine
        anomaly present) - return no boxes rather than flag noise.
    """
    if reference is None:
        reference = load_reference()

    if reference.shape != gray.shape:
        reference = cv2.resize(reference, (gray.shape[1], gray.shape[0]))

    mask_bool = mask.astype(bool)
    pill_area = int(mask_bool.sum())

    if pill_area == 0:
        return [], np.zeros_like(gray)

    gray_norm = _normalize_to_reference(gray, reference, mask_bool)

    gray_blur = cv2.GaussianBlur(gray_norm, (5, 5), 0)
    reference_blur = cv2.GaussianBlur(reference, (5, 5), 0)

    diff = cv2.absdiff(gray_blur, reference_blur)
    diff[~mask_bool] = 0

    otsu_thresh, anomaly_mask = cv2.threshold(
        diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # NEW: if Otsu's own computed threshold is too low, the diff is just
    # noise floor - there's nothing worth flagging. Bail out early.
    if otsu_thresh < min_diff_threshold:
        return [], anomaly_mask

    open_kernel = np.ones((3, 3), np.uint8)
    anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_OPEN, open_kernel)

    # Softer dilation - just enough to merge adjacent pixels of a REAL
    # defect into one blob, not enough to inflate noise specks into
    # 90+ pixel "regions".
    dilate_kernel = np.ones((3, 3), np.uint8)
    anomaly_mask = cv2.dilate(anomaly_mask, dilate_kernel, iterations=1)

    contours, _ = cv2.findContours(
        anomaly_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    max_area = pill_area * max_area_fraction

    kept = [
        c for c in contours
        if min_area <= cv2.contourArea(c) <= max_area
    ]
    kept = sorted(kept, key=cv2.contourArea, reverse=True)[:max_regions]

    boxes = [cv2.boundingRect(c) for c in kept]

    return boxes, anomaly_mask


if __name__ == "__main__":
    build_reference()