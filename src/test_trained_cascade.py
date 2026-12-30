"""
Sanity check that a trained cascade_pill.xml is being picked up and used
by detect.py, and shows the resulting detection on a sample image.

Run this AFTER train_cascade.py (or after manually copying cascade.xml to
models/cascade_pill.xml).
"""
import os
import cv2
from config import TRAIN_DIR, OUTPUTS_DIR
from preprocess import preprocess_pipeline
from detect import detect_pill, CASCADE_PATH

print("Looking for cascade at:", CASCADE_PATH)
print("Exists:", os.path.exists(CASCADE_PATH))

sample_dir = os.path.join(TRAIN_DIR, "good")
sample_path = os.path.join(sample_dir, sorted(os.listdir(sample_dir))[0])

bgr, gray = preprocess_pipeline(sample_path)
result = detect_pill(gray)

print("bbox:", result["bbox"])
print("used_cascade:", result["used_cascade"], "<- should be True if cascade loaded correctly")

x, y, w, h = result["bbox"]
vis = bgr.copy()
cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
out_path = os.path.join(OUTPUTS_DIR, "demo_detection_trained_cascade.png")
cv2.imwrite(out_path, vis)
print("Saved visualisation ->", out_path)
