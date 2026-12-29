"""Classify waste images with the trained EfficientNetB0 model.

For each image it prints the predicted class, its confidence, the top-3 classes and the
inference time. With several images it also saves a CSV table and a figure of all results.

Usage:
    python src/predict.py samples/plastic_bottle.jpeg
    python src/predict.py samples/plastic_bottle.jpeg --gradcam     # also save a Grad-CAM heatmap
    python src/predict.py samples/plastic_bottle.jpeg --repeat 50   # average time over 50 runs
    python src/predict.py samples/*.jpeg                            # all photos -> CSV + figure

If a file name starts with a class name (e.g. glass_jar.jpeg), that class is used as the
true label so the table can show whether the prediction is correct.
"""
import argparse
import glob
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow info messages
# oneDNN made inference ~50x slower on our Windows test laptop (2000 ms vs 37 ms per image),
# so it is turned off by default. Set TF_ENABLE_ONEDNN_OPTS=1 to turn it back on.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import tensorflow as tf

from gradcam import CLASS_NAMES, DEFAULT_MODEL, ROOT, gradcam, load_image, load_model, save_overlay


def expand_paths(patterns):
    """Windows PowerShell does not expand *.jpeg itself, so we do it here."""
    paths = []
    for p in patterns:
        matches = sorted(glob.glob(p))
        paths.extend(matches if matches else [p])
    return paths


def true_label_from_name(path):
    prefix = os.path.basename(path).split("_")[0].lower()
    return prefix if prefix in CLASS_NAMES else ""


def save_sheet(rows, out_path):
    """Grid of all images with true label, prediction and confidence (black and white text)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(rows)
    cols = min(6, n)
    nrows = int(np.ceil(n / cols))
    plt.figure(figsize=(2.6 * cols, 3.0 * nrows))
    for i, r in enumerate(rows):
        plt.subplot(nrows, cols, i + 1)
        plt.imshow(tf.cast(load_image(r["path"]), tf.uint8).numpy())
        mark = "" if not r["true"] else ("  OK" if r["correct"] else "  WRONG")
        plt.title(f"true: {r['true'] or '?'}\npred: {r['pred']} ({r['confidence']:.2f}){mark}", fontsize=8)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Recyclable waste classification (EfficientNetB0)")
    parser.add_argument("images", nargs="+", help="one or more image paths (wildcards like samples/*.jpeg allowed)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="path to the .keras model file")
    parser.add_argument("--gradcam", action="store_true", help="also save a Grad-CAM heatmap for each image")
    parser.add_argument("--repeat", type=int, default=1, help="number of timed runs to average per image")
    parser.add_argument("--csv", default=os.path.join(ROOT, "results", "sample_predictions.csv"),
                        help="CSV output when several images are given")
    args = parser.parse_args()

    paths = expand_paths(args.images)
    model = load_model(args.model)

    @tf.function
    def infer(batch):
        return model(batch, training=False)

    device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    rows = []
    for path in paths:
        img = load_image(path)
        x = tf.expand_dims(img, 0)
        infer(x).numpy()  # warm-up: the first call builds the graph and is slow

        times = []
        for _ in range(max(1, args.repeat)):
            t0 = time.perf_counter()
            probs = infer(x).numpy()[0]
            times.append((time.perf_counter() - t0) * 1000)
        top = np.argsort(probs)[::-1][:3]

        print(f"\nImage:      {path}")
        print(f"Prediction: {CLASS_NAMES[top[0]]}  (confidence {probs[top[0]]:.2f})")
        print("Top-3:")
        for i in top:
            print(f"  {CLASS_NAMES[i]:10s} {probs[i]:.3f}")
        print(f"Inference time: {np.mean(times):.1f} ms per image on {device} (average of {len(times)} run(s))")

        if args.gradcam:
            cam, idx, conf = gradcam(model, img)
            name = os.path.splitext(os.path.basename(path))[0]
            out = os.path.join(ROOT, "results", f"gradcam_{name}.png")
            save_overlay(img, cam, f"pred: {CLASS_NAMES[idx]} ({conf:.2f})", out)
            print(f"Grad-CAM saved to: {out}")

        true = true_label_from_name(path)
        rows.append({
            "path": path.replace("\\", "/"),
            "true": true,
            "pred": CLASS_NAMES[top[0]],
            "confidence": round(float(probs[top[0]]), 4),
            "second": CLASS_NAMES[top[1]],
            "second_conf": round(float(probs[top[1]]), 4),
            "correct": (true == CLASS_NAMES[top[0]]) if true else None,
            "time_ms": round(float(np.mean(times)), 1),
        })

    if len(rows) > 1:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(args.csv, index=False)
        sheet = os.path.splitext(args.csv)[0] + ".png"
        save_sheet(rows, sheet)
        labelled = df[df["true"] != ""]
        print("\n" + "=" * 60)
        print(df[["path", "true", "pred", "confidence", "correct"]].to_string(index=False))
        if len(labelled):
            n_ok = int(labelled["correct"].sum())
            print(f"\nCorrect: {n_ok} / {len(labelled)}")
        print(f"Table saved to:  {args.csv}")
        print(f"Figure saved to: {sheet}")


if __name__ == "__main__":
    main()
