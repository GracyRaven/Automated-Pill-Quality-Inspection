"""
Preprocessing utilities.

Steps applied and why (for the report's Methodology section):
 - Resize: standardises resolution -> consistent cascade scale & processing time.
 - Grayscale conversion: Haar features and contour work operate on intensity.
 - CLAHE (local histogram equalisation): pill images have soft, fairly even
   lighting but CLAHE still helps normalise minor exposure differences between
   shots and boosts local contrast around cracks/scratches without blowing
   out the (already low) global contrast the way plain global equalisation
   would on a mostly-white pill against a black background.
 - Median blur: removes small sensor noise / specular speckle on the glossy
   pill coating before edge/contour detection, while preserving edges better
   than a Gaussian blur of the same kernel size.
"""
import cv2
import numpy as np
from config import IMG_SIZE


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def resize(img, size=IMG_SIZE):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def apply_clahe(gray, clip_limit=2.0, tile_grid=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(gray)


def denoise(gray, ksize=3):
    return cv2.medianBlur(gray, ksize)


def preprocess_pipeline(path, size=IMG_SIZE):
    """Full pipeline: returns (resized_bgr, preprocessed_gray)."""
    img = load_image(path)
    img = resize(img, size)
    gray = to_gray(img)
    gray = apply_clahe(gray)
    gray = denoise(gray)
    return img, gray


if __name__ == "__main__":
    import os
    from config import TRAIN_DIR

    sample = os.path.join(TRAIN_DIR, "good", sorted(os.listdir(os.path.join(TRAIN_DIR, "good")))[0])
    bgr, gray = preprocess_pipeline(sample)
    cv2.imwrite("/home/claude/pill_qc/outputs/demo_preprocessed.png", gray)
    print("Preprocessed sample saved. Shape:", gray.shape)