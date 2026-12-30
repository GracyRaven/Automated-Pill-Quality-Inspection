"""
Train and evaluate classifiers using STRATIFIED K-FOLD CROSS-VALIDATION
instead of a single fixed train/test split.

WHY THIS CHANGED FROM A SINGLE TRAIN/TEST SPLIT:
--------------------------------------------------
With only 5-8 test images per defect class, a single train/test split
gives very noisy performance estimates - getting one extra image right
or wrong on a 5-sample test set swings recall by 20 percentage points.
That made it impossible to tell whether a class was genuinely hard for
the model, or whether the small test set just happened to be unlucky.

5-fold cross-validation uses EVERY image for both training and
evaluation (across different folds), and reports performance aggregated
over all folds - a far more statistically stable estimate for a dataset
this small. This also means combining your original train/ and test/
folders into one pool; the notion of a fixed "test set" goes away in
favor of repeated held-out evaluation.

SMOTE is applied INSIDE each fold, fit only on that fold's training
portion - never on validation data, to avoid leaking synthetic
information into evaluation.

After cross-validation reports what to expect, ONE final model per task
is trained on the FULL dataset (with SMOTE) and saved - this is the
model your notebook's inspect_pill() actually uses day-to-day. The CV
results tell you how much to trust it; they aren't a second, separate
model.

Requires: pip install imbalanced-learn
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import time
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from imblearn.over_sampling import SMOTE

from config import OUTPUTS_DIR, MODELS_DIR, RANDOM_STATE
from features import FEATURE_NAMES

N_SPLITS = 5


def load_data():
    """
    Loads and COMBINES the original train_features.csv and
    test_features.csv into a single pool - cross-validation handles the
    train/evaluate split internally per fold, so a fixed pre-split is no
    longer needed (and was the source of the noisy small-test-set
    problem described above).
    """
    train_df = pd.read_csv(os.path.join(OUTPUTS_DIR, "train_features.csv"))
    test_df = pd.read_csv(os.path.join(OUTPUTS_DIR, "test_features.csv"))

    combined = pd.concat([train_df, test_df], ignore_index=True)

    print(f"Combined dataset: {len(combined)} total samples "
          f"({len(train_df)} from train/ + {len(test_df)} from test/)")

    return combined


def get_models():
    return {
        "SVM": SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance"
        ),
    }


def apply_smote(X_train, y_train):
    """
    Oversamples minority classes. k_neighbors is capped below the
    smallest class's sample count in THIS fold's training portion
    (which is smaller than the full class count, since ~1/N_SPLITS of
    it is held out for validation).
    """
    class_counts = pd.Series(y_train).value_counts()
    smallest_class_size = class_counts.min()

    if smallest_class_size < 2:
        return X_train, y_train

    k_neighbors = min(5, smallest_class_size - 1)

    smote = SMOTE(k_neighbors=k_neighbors, random_state=RANDOM_STATE)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    return X_resampled, y_resampled


def cross_validate_task(df, label_column, task_name):
    """
    Runs stratified K-fold CV for every model, collecting predictions
    across ALL folds (so every sample gets predicted exactly once, by a
    model that never saw it during training) to build one aggregate
    classification report per model - this is the trustworthy
    performance estimate, not any single fold in isolation.
    """
    X_all = df[FEATURE_NAMES].values
    y_all = df[label_column].values

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    print("\n")
    print("=" * 70)
    print(f"{task_name} ({N_SPLITS}-fold cross-validation)")
    print("=" * 70)

    results = {}

    for name, _ in get_models().items():
        y_true_all = []
        y_pred_all = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all), start=1):
            X_train, X_val = X_all[train_idx], X_all[val_idx]
            y_train, y_val = y_all[train_idx], y_all[val_idx]

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_val = scaler.transform(X_val)

            X_train, y_train = apply_smote(X_train, y_train)

            model = get_models()[name]
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)

            y_true_all.extend(y_val)
            y_pred_all.extend(y_pred)

        y_true_all = np.array(y_true_all)
        y_pred_all = np.array(y_pred_all)

        acc = accuracy_score(y_true_all, y_pred_all)
        precision = precision_score(
            y_true_all, 
            y_pred_all, 
            average="macro", 
            zero_division=0
        )
        recall = recall_score(
            y_true_all, 
            y_pred_all, 
            average="macro", 
            zero_division=0
        )
        f1 = f1_score(
            y_true_all, 
            y_pred_all, 
            average="macro", 
            zero_division=0
        )

        # Calculate False Positive Rate for binary classification
        fpr = None
        
        if task_name == "Binary Classification":

            cm = confusion_matrix(
                y_true_all,
                y_pred_all,
                labels=["good", "defective"]
            )

            tn, fp, fn, tp = cm.ravel()

            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

        print(f"\n{name} (aggregated over all {N_SPLITS} folds, every sample predicted once)")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-score : {f1:.4f}")

        if fpr is not None:
            print(f"False Positive Rate: {fpr:.4f}")

        print(classification_report(y_true_all, y_pred_all, zero_division=0))

        results[name] = {
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": fpr,
            "confusion_matrix": confusion_matrix(
                y_true_all, 
                y_pred_all
            ).tolist(),
        }

    best_model_name = max(results, key=lambda x: results[x]["f1"])
    print(f"\nBest Model ({task_name}): {best_model_name}  "
          f"(macro F1 = {results[best_model_name]['f1']:.4f}, "
          f"averaged across {N_SPLITS} folds)")

    return results, best_model_name


def train_final_model(df, label_column, best_model_name, suffix):
    """
    Trains ONE final model on the FULL dataset (all folds combined) using
    the model type that performed best in cross-validation. This is the
    model saved to disk and used by inspect_pill() in the notebook.
    """
    X_all = df[FEATURE_NAMES].values
    y_all = df[label_column].values

    scaler = StandardScaler()
    X_all = scaler.fit_transform(X_all)
    X_all, y_all = apply_smote(X_all, y_all)

    model = get_models()[best_model_name]
    model.fit(X_all, y_all)

    joblib.dump(
        {"model": model, "scaler": scaler, "feature_names": FEATURE_NAMES},
        os.path.join(MODELS_DIR, f"classifier_{suffix}.joblib"),
    )

    print(f"Saved final {suffix} model ({best_model_name}, trained on all "
          f"{len(df)} samples) -> classifier_{suffix}.joblib")


def main():

    start_time = time.time()

    df = load_data()

    binary_results, binary_best = cross_validate_task(
        df,
        "binary_label",
        "Binary Classification"
    )

    train_final_model(
        df,
        "binary_label",
        binary_best,
        "binary"
    )

    multiclass_results, multiclass_best = cross_validate_task(
        df,
        "label",
        "Multi-class Classification"
    )

    train_final_model(
        df,
        "label",
        multiclass_best,
        "multiclass"
    )

    summary = {
        "binary": binary_results,
        "multiclass": multiclass_results
    }

    with open(
        os.path.join(OUTPUTS_DIR, "classifier_results.json"),
        "w"
    ) as f:
        json.dump(summary, f, indent=4)

    end_time = time.time()

    print("\nResults saved.")
    print("Models saved in:", MODELS_DIR)
    print(
        f"Total training and evaluation time: "
        f"{end_time - start_time:.2f} seconds"
    )

if __name__ == "__main__":
    main()