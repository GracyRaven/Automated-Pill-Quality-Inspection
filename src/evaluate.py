"""
Generates report-ready evaluation artefacts from classifier_results.json:
 - confusion matrix heatmaps (binary + multiclass) as PNGs
 - a metrics summary CSV (accuracy/precision/recall/F1 per model per task)
 - approximate processing-time-per-image benchmark
"""
import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import OUTPUTS_DIR, TRAIN_DIR
from preprocess import preprocess_pipeline
from detect import detect_pill
from features import extract_features


def plot_confusion(cm, labels, title, out_path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(1.2 * len(labels) + 2, 1.2 * len(labels) + 2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def false_positive_rate(cm, labels, positive_label="defective", negative_label="good"):
    """
    FPR = FP / (FP + TN), computed for the 'defective' class as positive
    (i.e. how often a truly GOOD pill gets wrongly flagged as defective —
    the operationally important false-alarm rate for a QC line).
    Only meaningful for the binary task; returns None for multiclass.
    """
    if positive_label not in labels or negative_label not in labels:
        return None
    idx_pos = labels.index(positive_label)
    idx_neg = labels.index(negative_label)
    cm = np.array(cm)
    fp = cm[idx_neg, idx_pos]       # true=good, predicted=defective
    tn = cm[idx_neg, idx_neg]       # true=good, predicted=good
    return float(fp / (fp + tn)) if (fp + tn) > 0 else None


def summarize_metrics(results_json):
    rows = []
    for task, task_data in results_json.items():
        if task not in ("binary", "multiclass"):
            continue
        for model_name, r in task_data["results"].items():
            fpr = false_positive_rate(r["confusion_matrix"], r["labels"]) if task == "binary" else None
            rows.append({
                "task": task, "model": model_name,
                "accuracy": r["accuracy"], "macro_precision": r["macro_precision"],
                "macro_recall": r["macro_recall"], "macro_f1": r["macro_f1"],
                "false_positive_rate": fpr,
                "is_best": model_name == task_data["best_model"],
            })
    return pd.DataFrame(rows)


def benchmark_processing_time(n=30):
    good_dir = os.path.join(TRAIN_DIR, "good")
    files = sorted(os.listdir(good_dir))[:n]
    times = []
    for f in files:
        path = os.path.join(good_dir, f)
        t0 = time.time()
        bgr, gray = preprocess_pipeline(path)
        det = detect_pill(gray)
        _ = extract_features(bgr, gray, det)
        times.append(time.time() - t0)
    return {"mean_sec": float(np.mean(times)), "std_sec": float(np.std(times)), "n": n}


def main():
    with open(os.path.join(OUTPUTS_DIR, "classifier_results.json")) as f:
        results_json = json.load(f)

    # confusion matrices for the BEST model in each task
    for task in ("binary", "multiclass"):
        best = results_json[task]["best_model"]
        r = results_json[task]["results"][best]
        plot_confusion(r["confusion_matrix"], r["labels"],
                        f"{task.title()} — {best} (5-fold CV)",
                        os.path.join(OUTPUTS_DIR, f"confusion_{task}.png"))
        print(f"Saved confusion_{task}.png (best model: {best})")

    # metrics table
    df = summarize_metrics(results_json)
    df.to_csv(os.path.join(OUTPUTS_DIR, "metrics_summary.csv"), index=False)
    print("\nMetrics summary:\n", df.to_string(index=False))

    # processing time benchmark
    print("\nBenchmarking processing time per image...")
    timing = benchmark_processing_time()
    with open(os.path.join(OUTPUTS_DIR, "timing_benchmark.json"), "w") as f:
        json.dump(timing, f, indent=2)
    print(f"Mean processing time: {timing['mean_sec']*1000:.1f} ms/image "
          f"(± {timing['std_sec']*1000:.1f} ms, n={timing['n']})")


if __name__ == "__main__":
    main()
