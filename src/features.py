"""
Feature extraction for each detected pill.

Feature groups (see report Methodology for justification of each):
 - Shape:   area, perimeter, circularity, aspect ratio, solidity,
            extent (defect indicator: chips/cracks reduce circularity
            and solidity relative to a healthy oval pill).
 - Color:   mean/std of H, S, V within the pill mask (discoloration /
            contamination defects show up as color outliers) plus a
            "red-speck fraction" tuned to this dataset's natural red
            speckling vs. abnormal color patches.
 - Texture: GLCM contrast/homogeneity/energy/correlation and LBP
            histogram (captures surface irregularities: scratches,
            faulty imprints, cracks change local texture patterns).
"""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


def shape_features(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return dict(area=0, perimeter=0, circularity=0, aspect_ratio=0, solidity=0, extent=0)
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True)
    circularity = (4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0

    x, y, w, h = cv2.boundingRect(c)
    aspect_ratio = w / h if h > 0 else 0
    rect_area = w * h
    extent = area / rect_area if rect_area > 0 else 0

    hull = cv2.convexHull(c)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0

    return dict(area=area, perimeter=perimeter, circularity=circularity,
                aspect_ratio=aspect_ratio, solidity=solidity, extent=extent)


def color_features(bgr, mask):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = mask.astype(bool)
    if m.sum() == 0:
        return dict(h_mean=0, h_std=0, s_mean=0, s_std=0, v_mean=0, v_std=0, red_speck_frac=0)

    h_ch, s_ch, v_ch = hsv[..., 0][m], hsv[..., 1][m], hsv[..., 2][m]

    # reddish speckle pixels: hue near 0/180 with decent saturation
    red_mask = ((h_ch < 10) | (h_ch > 170)) & (s_ch > 60)
    red_frac = red_mask.sum() / m.sum()

    return dict(
        h_mean=float(h_ch.mean()), h_std=float(h_ch.std()),
        s_mean=float(s_ch.mean()), s_std=float(s_ch.std()),
        v_mean=float(v_ch.mean()), v_std=float(v_ch.std()),
        red_speck_frac=float(red_frac),
    )


def texture_features(gray, mask, bbox):
    x, y, w, h = bbox
    if w <= 1 or h <= 1:
        return dict(glcm_contrast=0, glcm_homogeneity=0, glcm_energy=0,
                     glcm_correlation=0, lbp_uniformity=0)
    roi = gray[y:y + h, x:x + w]

    glcm = graycomatrix(roi, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                         levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, "contrast").mean()
    homogeneity = graycoprops(glcm, "homogeneity").mean()
    energy = graycoprops(glcm, "energy").mean()
    correlation = graycoprops(glcm, "correlation").mean()

    lbp = local_binary_pattern(roi, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    lbp_uniformity = float(hist.max())  # peakiness of LBP histogram

    return dict(glcm_contrast=float(contrast), glcm_homogeneity=float(homogeneity),
                glcm_energy=float(energy), glcm_correlation=float(correlation),
                lbp_uniformity=lbp_uniformity)


def extract_features(bgr, gray, detection):
    bbox, mask = detection["bbox"], detection["mask"]
    feats = {}
    feats.update(shape_features(mask))
    feats.update(color_features(bgr, mask))
    feats.update(texture_features(gray, mask, bbox))
    return feats


FEATURE_NAMES = [
    "area", "perimeter", "circularity", "aspect_ratio", "solidity", "extent",
    "h_mean", "h_std", "s_mean", "s_std", "v_mean", "v_std", "red_speck_frac",
    "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
    "lbp_uniformity",
]


if __name__ == "__main__":
    import os
    from preprocess import preprocess_pipeline
    from detect import detect_pill
    from config import TRAIN_DIR

    sample = os.path.join(TRAIN_DIR, "good", sorted(os.listdir(os.path.join(TRAIN_DIR, "good")))[0])
    bgr, gray = preprocess_pipeline(sample)
    det = detect_pill(gray)
    feats = extract_features(bgr, gray, det)
    for k in FEATURE_NAMES:
        print(f"{k:>18s}: {feats[k]:.4f}")
