"""
Baseline: handcrafted features (HSV color histogram + HOG) + SVM classifier.

Steps
  1. Extract features for every image in splits/split.csv
  2. Choose SVM parameters (C, gamma) using ONLY the validation set
  3. Retrain on train + val with the best parameters
  4. Predict the test set once and save predictions in the shared format

Usage:
    python src/baseline_svm.py --split splits/split.csv
"""
import argparse
import warnings
import itertools
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)  # newer scikit-learn warns about probability=True

IMG_SIZE = 128          # images are resized to 128x128 before feature extraction
HSV_BINS = (8, 8, 8)    # 8 bins for H, S and V -> 512 color features
C_VALUES = [0.1, 1, 10, 100]
GAMMA_VALUES = ["scale", 1e-3, 1e-4]


def color_histogram(img_bgr: np.ndarray) -> np.ndarray:
    """3D HSV color histogram, normalized so it sums to 1."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(HSV_BINS),
                        [0, 180, 0, 256, 0, 256])
    hist = hist.flatten()
    return hist / (hist.sum() + 1e-8)


def hog_features(img_bgr: np.ndarray) -> np.ndarray:
    """HOG (shape / edge direction) features on the grayscale image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return hog(gray, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def extract_features(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return np.concatenate([color_histogram(img), hog_features(img)])


def features_for(df: pd.DataFrame, data_dir: str) -> np.ndarray:
    # split.csv stores short paths like "glass/glass1.jpg", so add the dataset folder
    return np.stack([extract_features(f"{data_dir}/{p}") for p in df["path"]])


def build_model(C, gamma):
    # StandardScaler: puts all features on the same scale (important for SVM)
    return make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, kernel="rbf",
                                               probability=True, random_state=42))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="splits/split.csv")
    parser.add_argument("--data_dir", default="data/dataset-resized")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    split = pd.read_csv(args.split)
    train_df = split[split["split"] == "train"]
    val_df = split[split["split"] == "val"]
    test_df = split[split["split"] == "test"]

    print("Extracting features...")
    t0 = time.time()
    X_train = features_for(train_df, args.data_dir)
    X_val = features_for(val_df, args.data_dir)
    y_train, y_val = train_df["label"].values, val_df["label"].values
    print(f"  feature length: {X_train.shape[1]}  ({time.time() - t0:.1f} s)")

    # ---- 1) choose parameters on the validation set (never on test) ----
    print("Tuning C and gamma on the validation set (macro F1):")
    best = None
    tuning_log = []
    for C, gamma in itertools.product(C_VALUES, GAMMA_VALUES):
        model = build_model(C, gamma).fit(X_train, y_train)
        f1 = f1_score(y_val, model.predict(X_val), average="macro")
        tuning_log.append({"C": C, "gamma": gamma, "val_macro_f1": round(f1, 4)})
        print(f"  C={C:<5} gamma={str(gamma):<6} val macro-F1={f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, C, gamma)
    best_f1, best_C, best_gamma = best
    print(f"Best: C={best_C}, gamma={best_gamma}, val macro-F1={best_f1:.4f}")

    # ---- 2) retrain on train + val with the chosen parameters ----
    final_model = build_model(best_C, best_gamma).fit(
        np.vstack([X_train, X_val]), np.concatenate([y_train, y_val]))
    joblib.dump(final_model, results_dir / "svm_model.joblib")

    # ---- 3) predict the test set once, timing the full path per image ----
    t0 = time.time()
    X_test = features_for(test_df, args.data_dir)
    proba = final_model.predict_proba(X_test)
    ms_per_image = (time.time() - t0) * 1000 / len(test_df)
    classes = final_model.classes_
    pred = classes[proba.argmax(axis=1)]

    out = pd.DataFrame({"path": test_df["path"].values,
                        "true": test_df["label"].values,
                        "pred": pred,
                        "confidence": proba.max(axis=1).round(4)})
    out.to_csv(results_dir / "svm_test_predictions.csv", index=False)

    info = {"model": "HSV histogram + HOG + SVM (RBF)",
            "feature_length": int(X_train.shape[1]),
            "best_C": best_C, "best_gamma": best_gamma,
            "val_macro_f1": round(best_f1, 4),
            "ms_per_image": round(ms_per_image, 2),
            "tuning": tuning_log}
    with open(results_dir / "svm_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"Test accuracy (quick check): {(out['true'] == out['pred']).mean():.4f}")
    print(f"Inference time: {ms_per_image:.2f} ms/image")
    print(f"Saved {results_dir / 'svm_test_predictions.csv'}")


if __name__ == "__main__":
    main()