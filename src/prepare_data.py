"""
Create one shared train / validation / test split for the TrashNet dataset.

Both models (SVM baseline and EfficientNetB0) must use the file this script
writes, so the comparison is fair.

Usage:
    python src/prepare_data.py --data_dir data/dataset-resized --out splits/split.csv
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def collect_images(data_dir: Path) -> pd.DataFrame:
    """Return a table with one row per image: path and label (folder name)."""
    rows = []
    for label in CLASSES:
        class_dir = data_dir / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({"path": f"{label}/{img_path.name}", "label": label})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/dataset-resized")
    parser.add_argument("--out", default="splits/split.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = collect_images(Path(args.data_dir))
    print(f"Found {len(df)} images")
    print(df["label"].value_counts().sort_index().to_string(), "\n")

    # 70% train, then split the remaining 30% in half -> 15% val, 15% test.
    # stratify keeps the same class ratio in every part.
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=args.seed)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=args.seed)

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")
    out_df = pd.concat([train_df, val_df, test_df]).sort_values(["split", "label", "path"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)

    print("Images per split and class:")
    print(pd.crosstab(out_df["label"], out_df["split"])[["train", "val", "test"]].to_string())
    print(f"\nSaved split to {args.out}")


if __name__ == "__main__":
    main()
