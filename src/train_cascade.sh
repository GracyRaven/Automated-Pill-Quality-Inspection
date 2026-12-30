#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Trains a CUSTOM Haar cascade for pill detection using the classic OpenCV
# command-line tools.
#
# IMPORTANT: `opencv_createsamples` and `opencv_traincascade` are NOT part of
# the pip `opencv-python` package and are not packaged for Ubuntu/Debian.
# You need ONE of:
#   (a) Windows: download an OpenCV release zip from https://opencv.org/releases/
#       -> the binaries are in <opencv>\build\x64\vc15\bin\
#   (b) Linux/Mac: build OpenCV from source with apps enabled:
#         git clone --branch 4.x https://github.com/opencv/opencv.git
#         cd opencv && mkdir build && cd build
#         cmake -DBUILD_opencv_apps=ON -DBUILD_LIST=apps,imgproc,imgcodecs,objdetect ..
#         make -j$(nproc)
#       -> binaries land in build/bin/
#
# Run generate_cascade_samples.py FIRST to produce positives.txt/negatives.txt
# and the pos/neg image folders under outputs/cascade_data/.
# ---------------------------------------------------------------------------
set -e

DATA_DIR="../outputs/cascade_data"
POS_TXT="$DATA_DIR/positives.txt"
NEG_TXT="$DATA_DIR/negatives.txt"
VEC_FILE="$DATA_DIR/positives.vec"
CASCADE_OUT="../models/cascade"

NUM_POS=$(wc -l < "$POS_TXT")
NUM_NEG=$(wc -l < "$NEG_TXT")

mkdir -p "$CASCADE_OUT"

echo "== Step 1: create .vec file from positive samples =="
opencv_createsamples -info "$POS_TXT" -num "$NUM_POS" -w 40 -h 24 -vec "$VEC_FILE"

echo "== Step 2: train cascade =="
# -numPos should be slightly less than total positives to leave margin for
# the boosting algorithm to discard hard samples across stages.
opencv_traincascade \
  -data "$CASCADE_OUT" \
  -vec "$VEC_FILE" \
  -bg "$NEG_TXT" \
  -numPos $((NUM_POS * 90 / 100)) \
  -numNeg "$NUM_NEG" \
  -numStages 10 \
  -w 40 -h 24 \
  -featureType HAAR \
  -minHitRate 0.995 \
  -maxFalseAlarmRate 0.5

echo "Done. Trained cascade.xml written to $CASCADE_OUT/cascade.xml"
echo "Copy/rename it to models/cascade_pill.xml to be picked up by detect.py"
