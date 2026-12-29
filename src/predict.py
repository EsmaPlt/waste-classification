"""Classify one waste image with the trained EfficientNetB0 model.

Prints the predicted class, its confidence, the top-3 classes and the inference time.

Usage:
    python src/predict.py path/to/photo.jpg
    python src/predict.py path/to/photo.jpg --gradcam          # also save a Grad-CAM heatmap
    python src/predict.py path/to/photo.jpg --repeat 50        # average time over 50 runs
"""
import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow info messages
# oneDNN made inference ~50x slower on our Windows test laptop (2000 ms vs 37 ms per image),
# so it is turned off by default. Set TF_ENABLE_ONEDNN_OPTS=1 to turn it back on.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import tensorflow as tf

from gradcam import CLASS_NAMES, DEFAULT_MODEL, ROOT, gradcam, load_image, load_model, save_overlay


def main():
    parser = argparse.ArgumentParser(description="Recyclable waste classification (EfficientNetB0)")
    parser.add_argument("image", help="path to the input image")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="path to the .keras model file")
    parser.add_argument("--gradcam", action="store_true", help="also save a Grad-CAM heatmap")
    parser.add_argument("--repeat", type=int, default=1, help="number of timed runs to average")
    args = parser.parse_args()

    model = load_model(args.model)
    img = load_image(args.image)
    x = tf.expand_dims(img, 0)

    @tf.function
    def infer(batch):
        return model(batch, training=False)

    infer(x).numpy()  # warm-up: the first call builds the graph and is slow

    times = []
    for _ in range(max(1, args.repeat)):
        t0 = time.perf_counter()
        probs = infer(x).numpy()[0]
        times.append((time.perf_counter() - t0) * 1000)

    device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    top = np.argsort(probs)[::-1][:3]

    print(f"\nImage:      {args.image}")
    print(f"Prediction: {CLASS_NAMES[top[0]]}  (confidence {probs[top[0]]:.2f})")
    print("Top-3:")
    for i in top:
        print(f"  {CLASS_NAMES[i]:10s} {probs[i]:.3f}")
    print(f"Inference time: {np.mean(times):.1f} ms per image on {device} (average of {len(times)} run(s))")

    if args.gradcam:
        cam, idx, conf = gradcam(model, img)
        name = os.path.splitext(os.path.basename(args.image))[0]
        out = os.path.join(ROOT, "results", f"gradcam_{name}.png")
        save_overlay(img, cam, f"pred: {CLASS_NAMES[idx]} ({conf:.2f})", out)
        print(f"Grad-CAM saved to: {out}")


if __name__ == "__main__":
    main()
