"""
Build feature datasets for supervised learning.

Creates:
    outputs/train_features.csv
    outputs/test_features.csv
"""

import os
import csv

from config import TRAIN_DIR, TEST_DIR, CLASSES, OUTPUTS_DIR
from preprocess import preprocess_pipeline
from detect import detect_pill
from features import extract_features, FEATURE_NAMES

def process_dataset(data_dir, out_csv, verbose_every=50):

    rows = []
    total = 0
    cascade_used = 0

    for label in CLASSES:

        class_dir = os.path.join(data_dir, label)

        if not os.path.isdir(class_dir):
            continue

        for file in sorted(os.listdir(class_dir)):

            if not file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue

            path = os.path.join(class_dir, file)

            try:

                bgr, gray = preprocess_pipeline(path)

                det = detect_pill(gray)

                feats = extract_features(
                    bgr,
                    gray,
                    det
                )

            except Exception as e:

                print(f"Skipped {path}: {e}")
                continue

            row = {
                "path": path,
                "label": label,
                "binary_label": "good" if label == "good" else "defective"
            }

            row.update(feats)

            rows.append(row)

            total += 1
            cascade_used += int(det["used_cascade"])

            if verbose_every and total % verbose_every == 0:
                print(f"Processed {total} images...")

    fieldnames = [
        "path",
        "label",
        "binary_label"
    ] + FEATURE_NAMES

    with open(out_csv, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(rows)

    print(f"\nSaved {len(rows)} samples -> {out_csv}")

    print(
        f"Cascade detected {cascade_used}/{total} images."
    )


def build():

    train_csv = os.path.join(
        OUTPUTS_DIR,
        "train_features.csv"
    )

    test_csv = os.path.join(
        OUTPUTS_DIR,
        "test_features.csv"
    )

    print("\nBuilding training dataset...\n")

    process_dataset(
        TRAIN_DIR,
        train_csv
    )

    print("\nBuilding testing dataset...\n")

    process_dataset(
        TEST_DIR,
        test_csv
    )

    return train_csv, test_csv


if __name__ == "__main__":

    build()