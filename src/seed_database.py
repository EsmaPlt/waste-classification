"""
Classify every image in a folder (and its subfolders) and store the results in the
WasteSort database, so the console has history and statistics before a session starts.

The results are real model predictions, stored with the real time of classification.
Images already in the database are skipped, so the script can be run again safely.

Usage:
    python src/seed_database.py path\\to\\folder
    python src/seed_database.py path\\to\\folder --dry-run     # only count the images
    python src/seed_database.py --test-split                    # the 380 test images from splits/split.csv
"""
import csv
import argparse
import os
import sys
import time
from datetime import datetime

# gradcam.py turns oneDNN off before TensorFlow loads (much faster on Windows CPUs)
from gradcam import CLASS_NAMES, DEFAULT_MODEL, load_image, load_model

import numpy as np
import tensorflow as tf

from app import DB_PATH, IMAGE_TYPES, ROOT, Database


def find_images(folder):
    found = []
    for dirpath, _, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith(IMAGE_TYPES):
                found.append(os.path.abspath(os.path.join(dirpath, f)))
    return found


def test_split_images(data_dir):
    """Absolute paths of the test images listed in splits/split.csv (never used for training or tuning)."""
    with open(os.path.join(ROOT, "splits", "split.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    return [os.path.abspath(os.path.join(data_dir, r["path"])) for r in rows]


def main():
    parser = argparse.ArgumentParser(description="Load a folder of images into the WasteSort database")
    parser.add_argument("folder", nargs="?", help="folder with waste images (subfolders are included)")
    parser.add_argument("--test-split", action="store_true",
                        help="use the test images from splits/split.csv instead of a folder")
    parser.add_argument("--data_dir", default=os.path.join(ROOT, "data", "dataset-resized"),
                        help="TrashNet folder, used with --test-split")
    parser.add_argument("--dry-run", action="store_true", help="only list how many images would be added")
    args = parser.parse_args()

    if args.test_split:
        images = test_split_images(args.data_dir)
        missing = [p for p in images if not os.path.exists(p)]
        if missing:
            sys.exit(f"{len(missing)} test images not found, e.g. {missing[0]}\nCheck --data_dir.")
    elif args.folder and os.path.isdir(args.folder):
        images = find_images(args.folder)
    else:
        sys.exit("Give a folder of images, or use --test-split.")

    db = Database(DB_PATH)
    known = {os.path.abspath(e["path"]) for e in db.items()}
    new = [p for p in images if p not in known]
    print(f"Found {len(images)} images, {len(images) - len(new)} already in the database, "
          f"{len(new)} to classify.")
    if args.dry_run or not new:
        return

    print("Loading the model...")
    model = load_model(DEFAULT_MODEL)

    @tf.function
    def infer(batch):
        return model(batch, training=False)

    infer(tf.zeros((1, 224, 224, 3)))  # warm-up

    counts = {c: 0 for c in CLASS_NAMES}
    skipped = 0
    t_start = time.time()
    for i, path in enumerate(new, start=1):
        try:
            img = load_image(path)
        except Exception as e:  # unreadable or unsupported file
            skipped += 1
            print(f"[{i}/{len(new)}] skipped {os.path.basename(path)}: {e}")
            continue
        t0 = time.perf_counter()
        probs = infer(tf.expand_dims(img, 0)).numpy()[0]
        ms = (time.perf_counter() - t0) * 1000
        top = int(np.argmax(probs))
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        db.add(ts, path, "batch", CLASS_NAMES[top], float(probs[top]), ms, probs)
        counts[CLASS_NAMES[top]] += 1
        print(f"[{i}/{len(new)}] {os.path.basename(path):40s} {CLASS_NAMES[top]:10s} {probs[top]:.0%}")

    done = len(new) - skipped
    print(f"\nAdded {done} images in {time.time() - t_start:.0f} s ({skipped} skipped).")
    print("Predicted classes: " + ", ".join(f"{c} {n}" for c, n in counts.items()))
    print(f"Database: {DB_PATH}")


if __name__ == "__main__":
    main()
