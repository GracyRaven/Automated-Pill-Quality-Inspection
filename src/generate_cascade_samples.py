"""
Generates the positive/negative sample files needed to train a CUSTOM Haar
cascade with OpenCV's classic `opencv_createsamples` / `opencv_traincascade`
command-line tools.

WHY THIS SCRIPT EXISTS
-----------------------
OpenCV only ships pretrained cascades for faces/eyes/etc. There is no
pretrained "pill" cascade, so a custom one must be trained. The training
tools (`opencv_traincascade`, `opencv_createsamples`) are C++ binaries that
are NOT included in the `opencv-python` / `opencv-python-headless` pip
packages and are not packaged by Ubuntu either (confirmed: `apt search
opencv` has no traincascade package). To train a cascade you need either:
  (a) a full OpenCV source build with `-DBUILD_opencv_apps=ON`, or
  (b) the official OpenCV Windows release zip, which still bundles
      opencv_traincascade.exe / opencv_createsamples.exe under
      <opencv>\\build\\x64\\vc15\\bin\\
This script only prepares the data; run the actual training command
(see train_cascade.sh) on a machine that has those binaries.

WHAT IT PRODUCES
-----------------
 - positives.txt : one line per positive sample, format expected by
   opencv_createsamples:  "<path> <num_objects> x y w h"
   Here num_objects=1, and (x,y,w,h) is the bounding box of the pill,
   found automatically via Otsu thresholding + largest contour (the pill
   is the only bright object on a black background in this dataset).
 - negatives.txt : one path per line to background patches (crops taken
   from the black background regions of the same images) — these teach
   the cascade what "not a pill" looks like.
"""
import os
import cv2
import numpy as np
from config import TRAIN_DIR, TEST_DIR, IMG_SIZE, OUTPUTS_DIR

CASCADE_DATA_DIR = os.path.join(OUTPUTS_DIR, "cascade_data")
POS_DIR = os.path.join(CASCADE_DATA_DIR, "pos")
NEG_DIR = os.path.join(CASCADE_DATA_DIR, "neg")


def find_pill_bbox(gray):
    """Otsu threshold + largest contour -> (x, y, w, h)."""
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    return cv2.boundingRect(c)


def all_train_good_images():
    good_dir = os.path.join(TRAIN_DIR, "good")
    return [os.path.join(good_dir, f) for f in sorted(os.listdir(good_dir)) if f.endswith(".png")]


def generate(n_neg_patches_per_image=4, neg_patch_size=40):
    os.makedirs(POS_DIR, exist_ok=True)
    os.makedirs(NEG_DIR, exist_ok=True)

    pos_lines = []
    neg_paths = []
    rng = np.random.default_rng(42)

    for i, path in enumerate(all_train_good_images()):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        bbox = find_pill_bbox(gray)
        if bbox is None:
            continue
        x, y, w, h = bbox

        pos_path = os.path.join(POS_DIR, f"pos_{i:04d}.png")
        cv2.imwrite(pos_path, img)
        pos_lines.append(f"{pos_path} 1 {x} {y} {w} {h}")

        # sample background patches OUTSIDE the pill's bounding box as negatives
        placed = 0
        attempts = 0
        while placed < n_neg_patches_per_image and attempts < 50:
            attempts += 1
            px = rng.integers(0, IMG_SIZE - neg_patch_size)
            py = rng.integers(0, IMG_SIZE - neg_patch_size)
            # reject if patch overlaps pill bbox
            if not (px + neg_patch_size < x or px > x + w or py + neg_patch_size < y or py > y + h):
                continue
            patch = gray[py:py + neg_patch_size, px:px + neg_patch_size]
            neg_path = os.path.join(NEG_DIR, f"neg_{i:04d}_{placed}.png")
            cv2.imwrite(neg_path, patch)
            neg_paths.append(neg_path)
            placed += 1

    pos_txt = os.path.join(CASCADE_DATA_DIR, "positives.txt")
    neg_txt = os.path.join(CASCADE_DATA_DIR, "negatives.txt")
    with open(pos_txt, "w") as f:
        f.write("\n".join(pos_lines) + "\n")
    with open(neg_txt, "w") as f:
        f.write("\n".join(neg_paths) + "\n")

    print(f"Wrote {len(pos_lines)} positive samples -> {pos_txt}")
    print(f"Wrote {len(neg_paths)} negative samples -> {neg_txt}")
    print(f"Sample images saved under {CASCADE_DATA_DIR}")


if __name__ == "__main__":
    generate()
