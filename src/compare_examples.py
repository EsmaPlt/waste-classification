"""
Compare the SVM baseline and the CNN image by image, and make a figure with
representative successes and failures for the report.

For every test image it checks which model was right:
  - both right
  - only CNN right   (the CNN fixed an SVM mistake)
  - only SVM right   (the CNN made a mistake the SVM did not)
  - both wrong

It also runs McNemar's test, which checks whether the difference between the
two models on the SAME test images is statistically significant.

Usage:
    python src/compare_examples.py
Outputs:
    results/agreement.csv            counts for the four groups + McNemar result
    results/examples_comparison.png  image grid for the report and slides
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import chi2

N_PER_ROW = 5
SEED = 42

GROUPS = [
    ("both_right", "Both correct"),
    ("only_cnn_right", "SVM wrong, CNN correct"),
    ("only_svm_right", "SVM correct, CNN wrong"),
    ("both_wrong", "Both wrong"),
]


def load(svm_csv, cnn_csv):
    svm = pd.read_csv(svm_csv).rename(columns={"pred": "svm_pred", "confidence": "svm_conf"})
    cnn = pd.read_csv(cnn_csv).rename(columns={"pred": "cnn_pred", "confidence": "cnn_conf"})
    df = svm.merge(cnn[["path", "cnn_pred", "cnn_conf"]], on="path", how="inner")
    if len(df) != len(svm) or len(df) != len(cnn):
        raise ValueError("The two prediction files do not contain the same test images")

    svm_ok = df["true"] == df["svm_pred"]
    cnn_ok = df["true"] == df["cnn_pred"]
    df["group"] = "both_wrong"
    df.loc[svm_ok & cnn_ok, "group"] = "both_right"
    df.loc[~svm_ok & cnn_ok, "group"] = "only_cnn_right"
    df.loc[svm_ok & ~cnn_ok, "group"] = "only_svm_right"
    return df


def mcnemar(b, c):
    """McNemar's test with continuity correction.
    b = only CNN right, c = only SVM right. Images both got right or both got wrong do not matter."""
    if b + c == 0:
        return 0.0, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return stat, chi2.sf(stat, df=1)


def pick_examples(df, group):
    rows = df[df["group"] == group]
    if group == "only_cnn_right":
        # show the glass / plastic fixes first, since that was the SVM's biggest problem
        gp = rows[rows["true"].isin(["glass", "plastic"])]
        rest = rows.drop(gp.index)
        rows = pd.concat([gp.sample(frac=1, random_state=SEED), rest.sample(frac=1, random_state=SEED)])
        return rows.head(N_PER_ROW)
    # otherwise one image per class where possible, so the row is varied
    rows = rows.sample(frac=1, random_state=SEED)
    picked = rows.drop_duplicates("true").head(N_PER_ROW)
    if len(picked) < N_PER_ROW:
        picked = pd.concat([picked, rows.drop(picked.index)]).head(N_PER_ROW)
    return picked


def make_figure(df, data_dir, out_path):
    fig, axes = plt.subplots(len(GROUPS), N_PER_ROW, figsize=(N_PER_ROW * 2.4, len(GROUPS) * 2.9))
    for r, (group, title) in enumerate(GROUPS):
        examples = pick_examples(df, group)
        for c in range(N_PER_ROW):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(examples):
                continue
            row = examples.iloc[c]
            img = cv2.imread(str(Path(data_dir) / row["path"]))
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(f"True: {row['true']}\nSVM: {row['svm_pred']}\nCNN: {row['cnn_pred']} ({row['cnn_conf']:.2f})",
                         fontsize=8)
        n = (df["group"] == group).sum()
        axes[r, 0].text(-0.15, 0.5, f"{title}\n(n={n})", transform=axes[r, 0].transAxes,
                        rotation=90, ha="right", va="center", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--svm", default="results/svm_test_predictions.csv")
    parser.add_argument("--cnn", default="results/cnn_test_predictions.csv")
    parser.add_argument("--data_dir", default="data/dataset-resized")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    df = load(args.svm, args.cnn)

    counts = df["group"].value_counts().reindex([g for g, _ in GROUPS], fill_value=0)
    b, c = int(counts["only_cnn_right"]), int(counts["only_svm_right"])
    stat, p = mcnemar(b, c)

    print(f"Test images: {len(df)}")
    for g, title in GROUPS:
        print(f"  {title:<24} {counts[g]:>4}")
    print(f"\nMcNemar's test: chi2 = {stat:.2f}, p = {p:.2e}")
    print("Difference is statistically significant (p < 0.05)" if p < 0.05
          else "Difference is NOT statistically significant (p >= 0.05)")

    summary = pd.DataFrame({"group": [t for _, t in GROUPS], "count": counts.values})
    summary.loc[len(summary)] = ["McNemar chi2", round(stat, 3)]
    summary.loc[len(summary)] = ["McNemar p-value", f"{p:.2e}"]
    summary.to_csv(out_dir / "agreement.csv", index=False)

    make_figure(df, args.data_dir, out_dir / "examples_comparison.png")
    print(f"\nSaved {out_dir / 'agreement.csv'} and {out_dir / 'examples_comparison.png'}")


if __name__ == "__main__":
    main()
