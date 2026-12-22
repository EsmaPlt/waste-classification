"""Grad-CAM heatmaps for the EfficientNetB0 waste classifier.

Grad-CAM shows which regions of the image the model used for its decision.
Red areas had the strongest influence on the predicted class, blue areas little or none.

Usage:
    python src/gradcam.py path/to/photo.jpg
    python src/gradcam.py path/to/photo.jpg --model models/efficientnetb0_trashnet.keras --out results/gradcam_photo.png
"""
import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow info messages
# oneDNN made inference ~50x slower on our Windows test laptop (2000 ms vs 37 ms per image),
# so it is turned off by default. Set TF_ENABLE_ONEDNN_OPTS=1 to turn it back on.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")  # save figures to files, no window needed
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMG_SIZE = 224
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "models", "efficientnetb0_trashnet.keras")


def load_image(path):
    """Read an image as a (224, 224, 3) float32 tensor with values 0-255.

    The model was trained on 0-255 inputs (EfficientNet normalises internally).
    exif_transpose fixes the rotation of phone photos.
    """
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    arr = tf.convert_to_tensor(np.asarray(img), dtype=tf.float32)
    return tf.image.resize(arr, (IMG_SIZE, IMG_SIZE))  # same resize as in training


def load_model(path=DEFAULT_MODEL):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            "Download efficientnetb0_trashnet.keras (link in README) into the models/ folder."
        )
    return tf.keras.models.load_model(path)


def gradcam(model, img):
    """Return (heatmap 7x7 in 0-1, predicted class index, confidence)."""
    base = model.get_layer("efficientnetb0")
    gap = model.get_layer("global_average_pooling2d")
    dense = model.get_layer("dense")

    x = tf.expand_dims(img, 0)
    with tf.GradientTape() as tape:
        conv = base(x, training=False)          # (1, 7, 7, 1280) feature maps
        tape.watch(conv)
        preds = dense(gap(conv))                # (1, 6) class probabilities
        idx = int(tf.argmax(preds[0]))
        score = preds[:, idx]
    grads = tape.gradient(score, conv)          # how much the score depends on each map
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy(), idx, float(preds[0, idx])


def save_overlay(img, cam, title, out_path):
    """Save original image and Grad-CAM overlay side by side."""
    cam_big = tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE)).numpy()[..., 0]
    shown = tf.cast(img, tf.uint8).numpy()
    plt.figure(figsize=(7, 3.6))
    plt.subplot(1, 2, 1)
    plt.imshow(shown)
    plt.title("input")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(shown)
    plt.imshow(cam_big, cmap="jet", alpha=0.45)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Grad-CAM heatmap for one waste image")
    parser.add_argument("image", help="path to the input image")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="path to the .keras model file")
    parser.add_argument("--out", default=None, help="output PNG (default: results/gradcam_<name>.png)")
    args = parser.parse_args()

    model = load_model(args.model)
    img = load_image(args.image)
    cam, idx, conf = gradcam(model, img)

    name = os.path.splitext(os.path.basename(args.image))[0]
    out = args.out or os.path.join(ROOT, "results", f"gradcam_{name}.png")
    save_overlay(img, cam, f"pred: {CLASS_NAMES[idx]} ({conf:.2f})", out)
    print(f"Prediction: {CLASS_NAMES[idx]} (confidence {conf:.2f})")
    print(f"Grad-CAM saved to: {out}")


if __name__ == "__main__":
    main()
