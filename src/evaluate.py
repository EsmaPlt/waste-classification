"""
Evaluate and compare models from their test prediction files.

Each prediction CSV must have the columns: path, true, pred, confidence

Usage:
    python src/evaluate.py results/svm_test_predictions.csv results/cnn_test_predictions.csv
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def model_name(csv_path: Path) -> str:
    # "svm_test_predictions.csv" -> "svm"
    return csv_path.stem.replace("_test_predictions", "")


def plot_confusion(cm, name, out_path):
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Greys")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Confusion matrix - {name}")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, cm[i, j], ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def evaluate(csv_path: Path, out_dir: Path) -> dict:
    df = pd.read_csv(csv_path)
    name = model_name(csv_path)
    y_true, y_pred = df["true"], df["pred"]

    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    summary = {"model": name,
               "n_test_images": len(df),
               "accuracy": round(accuracy_score(y_true, y_pred), 4),
               "macro_precision": round(p, 4),
               "macro_recall": round(r, 4),
               "macro_f1": round(f1, 4)}

    report = classification_report(y_true, y_pred, labels=CLASSES,
                                   zero_division=0, output_dict=True)
    pd.DataFrame(report).T.round(4).to_csv(out_dir / f"{name}_per_class.csv")

    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    plot_confusion(cm, name, out_dir / f"{name}_confusion_matrix.png")

    # wrong predictions, most confident first -> useful for failure analysis
    wrong = df[df["true"] != df["pred"]].sort_values("confidence", ascending=False)
    wrong.to_csv(out_dir / f"{name}_errors.csv", index=False)

    print(f"\n=== {name} ===")
    print(classification_report(y_true, y_pred, labels=CLASSES, zero_division=0, digits=4))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction_files", nargs="+")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = [evaluate(Path(p), out_dir) for p in args.prediction_files]
    table = pd.DataFrame(summaries).set_index("model")

    # add inference time if the model saved an info file (e.g. svm_info.json)
    for name in table.index:
        info_file = out_dir / f"{name}_info.json"
        if info_file.exists():
            info = json.loads(info_file.read_text())
            # SVM saves "ms_per_image", the CNN notebook saves "inference_ms_per_image"
            table.loc[name, "ms_per_image"] = info.get("ms_per_image", info.get("inference_ms_per_image"))

    table.to_csv(out_dir / "comparison.csv")
    print("\n=== Comparison ===")
    print(table.to_string())
    print(f"\nSaved results to {out_dir}/")


if __name__ == "__main__":
    main()
