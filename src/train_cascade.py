"""
Runs opencv_createsamples + opencv_traincascade as subprocesses, i.e. the
Python equivalent of the two command-line steps used to train the custom
pill-detection Haar cascade.

REQUIRES: opencv_createsamples.exe / opencv_traincascade.exe from an OpenCV
3.4.x Windows build (these tools were removed from OpenCV 4.0+ prebuilt
binaries and source builds -- see README for details). Edit CREATESAMPLES_EXE
and TRAINCASCADE_EXE below to point at your actual .exe paths.

Run fix_cascade_paths.py BEFORE this script if positives.txt/negatives.txt
were generated on a different machine/OS than the one training the cascade
(their image paths need to be relative, not absolute paths from the
generating machine).
"""
import os
import subprocess
from config import OUTPUTS_DIR, MODELS_DIR

# --- EDIT THESE to your actual OpenCV 3.4.x bin folder ---
CREATESAMPLES_EXE = r"C:\Users\user\Downloads\DSA 4050\Haar cascade\opencv\build\x64\vc15\bin\opencv_createsamples.exe"
TRAINCASCADE_EXE = r"C:\Users\user\Downloads\DSA 4050\Haar cascade\opencv\build\x64\vc15\bin\opencv_traincascade.exe"

CASCADE_DATA_DIR = os.path.join(OUTPUTS_DIR, "cascade_data")
CASCADE_OUT_DIR = os.path.join(MODELS_DIR, "cascade")

WIDTH, HEIGHT = 40, 24
NUM_STAGES = 10
MIN_HIT_RATE = 0.995
MAX_FALSE_ALARM = 0.5


def count_lines(path):
    with open(path) as f:
        return sum(1 for l in f if l.strip())


def run(cmd, cwd):
    print("Running:", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print("STDERR:", result.stderr)
        raise RuntimeError(f"Command failed with exit code {result.returncode}")
    return result


def create_samples():
    num_pos = count_lines(os.path.join(CASCADE_DATA_DIR, "positives.txt"))
    vec_path = os.path.join(CASCADE_DATA_DIR, "positives.vec")
    cmd = [
        CREATESAMPLES_EXE,
        "-info", "positives.txt",
        "-num", str(num_pos),
        "-w", str(WIDTH), "-h", str(HEIGHT),
        "-vec", "positives.vec",
    ]
    # cwd = CASCADE_DATA_DIR so the relative pos/... paths in positives.txt resolve
    run(cmd, cwd=CASCADE_DATA_DIR)
    print(f"Created {vec_path}")
    return num_pos


def train_cascade(num_pos):
    os.makedirs(CASCADE_OUT_DIR, exist_ok=True)
    num_neg = count_lines(os.path.join(CASCADE_DATA_DIR, "negatives.txt"))
    numPos_arg = int(num_pos * 0.9)  # leave margin, matches train_cascade.sh

    cmd = [
        TRAINCASCADE_EXE,
        "-data", CASCADE_OUT_DIR,
        "-vec", "positives.vec",
        "-bg", "negatives.txt",
        "-numPos", str(numPos_arg),
        "-numNeg", str(num_neg),
        "-numStages", str(NUM_STAGES),
        "-w", str(WIDTH), "-h", str(HEIGHT),
        "-featureType", "HAAR",
        "-minHitRate", str(MIN_HIT_RATE),
        "-maxFalseAlarmRate", str(MAX_FALSE_ALARM),
    ]
    # cwd = CASCADE_DATA_DIR so the relative neg/... paths in negatives.txt resolve
    run(cmd, cwd=CASCADE_DATA_DIR)
    print(f"Training complete. cascade.xml should be in {CASCADE_OUT_DIR}")


def install_cascade():
    """Copies the trained cascade.xml into models/cascade_pill.xml, where
    detect.py automatically looks for it."""
    import shutil
    src = os.path.join(CASCADE_OUT_DIR, "cascade.xml")
    dst = os.path.join(MODELS_DIR, "cascade_pill.xml")
    if not os.path.exists(src):
        print(f"cascade.xml not found at {src} -- training may not have finished.")
        return
    shutil.copy(src, dst)
    print(f"Installed cascade -> {dst}")


if __name__ == "__main__":
    num_pos = create_samples()
    train_cascade(num_pos)
    install_cascade()
