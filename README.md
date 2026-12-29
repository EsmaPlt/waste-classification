# Recyclable Waste Classification Using Transfer Learning

SENG435 Introduction to Digital Image Processing – course project
Esma Hatun Polat (22050911006), Ceyda Erginyürek (22050911001)

The application takes a photo of a single waste item and classifies it into one of six classes: **cardboard, glass, metal, paper, plastic, trash**. It compares an intelligent method, **EfficientNetB0 transfer learning**, with a classical baseline, an **HSV color histogram + HOG + SVM** classifier, on the same test images.

## Results

Both models were evaluated once on the same held-out test set (380 images).

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| HSV + HOG + SVM (baseline) | 0.745 | 0.741 | 0.735 | 0.737 |
| EfficientNetB0 (transfer learning) | **0.895** | **0.910** | **0.871** | **0.885** |

Inference time per image:

| Model | Laptop 1: Intel Core i7-7500U CPU | Laptop 2: Intel Core i7-10750H CPU | Colab Tesla T4 GPU |
|---|---|---|---|
| HSV + HOG + SVM | 7.1 ms | – | – |
| EfficientNetB0 | 52.2 ms | 35.8 ms | 40.6 ms |

CNN CPU times are averages of 50 runs after one warm-up run (`predict.py --repeat 50`). The SVM time includes feature extraction and was averaged over the 380 test images.

McNemar's test on the per-image results: χ² = 36.89, p = 1.25 × 10⁻⁹. The CNN corrected 71 SVM errors and introduced 14 new ones.

Full outputs are in `results/`: `comparison.csv`, per-class metrics, confusion matrices, error lists, `examples_comparison.png`, Grad-CAM figures and training curves.

## Project structure

```
waste-classification/
├── README.md
├── requirements.txt
├── data/                     # TrashNet goes here (not on GitHub)
├── models/                   # trained CNN goes here (not on GitHub, see "Trained model")
├── splits/split.csv          # shared train / val / test split (path, label, split)
├── src/
│   ├── prepare_data.py       # creates the stratified 70/15/15 split
│   ├── baseline_svm.py       # HSV histogram + HOG + SVM baseline
│   ├── evaluate.py           # metrics, confusion matrices, comparison table
│   ├── compare_examples.py   # per-image comparison, McNemar test, example figure
│   ├── predict.py            # demo: classify one image with the CNN
│   ├── gradcam.py            # Grad-CAM heatmap for one image
│   ├── app.py                # WasteSort desktop application (Tkinter + SQLite)
│   └── seed_database.py      # load a folder of images into the application database
├── notebooks/train_cnn.ipynb # EfficientNetB0 training (Google Colab)
├── samples/                  # example input images and their outputs
└── results/                  # all reported numbers and figures
```

## Requirements

**Software:** Python 3.12. Exact library versions are in `requirements.txt`.

Tested with Python 3.12.10 (laptop 1) and Python 3.14.8 (laptop 2) on Windows, both with TensorFlow 2.22.1 and Keras 3.16.0.

**Hardware used:**
- Baseline, evaluation and demo: laptop 1 with an Intel Core i7-7500U CPU (2.70 GHz), no GPU
- Demo and CPU timing: laptop 1 and laptop 2 (Intel Core i7-10750H, 12 logical cores), both Windows, CPU only
- CNN training: Google Colab with a Tesla T4 GPU (free tier)

The demo (`predict.py`) runs on a normal laptop CPU. A GPU is only needed to retrain the CNN in reasonable time.

**Note on CPU speed:** on Windows, TensorFlow's oneDNN optimizations made CNN inference about 50 times slower on our test laptop (about 2000 ms instead of about 36 ms per image, with the same predictions). `predict.py` and `gradcam.py` therefore turn oneDNN off by default (`TF_ENABLE_ONEDNN_OPTS=0`). Set `TF_ENABLE_ONEDNN_OPTS=1` before running to turn it back on.

## Installation

```
git clone https://github.com/EsmaPlt/waste-classification.git
cd waste-classification
python -m pip install -r requirements.txt
```

## Dataset

TrashNet (Thung and Yang, 2016): https://github.com/garythung/trashnet
2,527 images, 6 classes, one object per image on a white background, resized version 512×384.

Download and unzip it into `data/` (Windows PowerShell):

```
Invoke-WebRequest -Uri "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip" -OutFile "data\dataset-resized.zip"
Expand-Archive -Path "data\dataset-resized.zip" -DestinationPath "data" -Force
```

The folders must be `data/dataset-resized/<class>/`.

## Trained model

The trained EfficientNetB0 model is about 27 MB, so it is not stored on GitHub.

Download link: https://drive.google.com/file/d/1gdhjzZvywJm2LOTl3k3r23NuMvraaYM5/view?usp=drive_link

Save it as `models/efficientnetb0_trashnet.keras`.

## Running the demo

Classify one image and print the class, confidence, top-3 classes and inference time:

```
python src/predict.py samples/glass_example.jpg
python src/predict.py samples/glass_example.jpg --gradcam      # also save a Grad-CAM heatmap
python src/predict.py samples/glass_example.jpg --repeat 50    # average time over 50 runs
```

Any photo of a single waste item can be used as input.

Example output (laptop 1, CPU):

```
Image:      samples/glass_example.jpg
Prediction: glass  (confidence 0.99)
Top-3:
  glass      0.987
  plastic    0.013
  metal      0.000
Inference time: 52.2 ms per image on CPU (average of 50 run(s))
```

This glass jar was classified as plastic by the SVM baseline and correctly as glass by the CNN.

## Desktop application (WasteSort)

`src/app.py` is a desktop console for staff at a waste sorting station. It uses the trained CNN and stores every classification in a local SQLite database (`data/wastesort.db`), so history and statistics are kept between sessions.

```
python src/app.py
```

| View | What it does |
|---|---|
| Classify item | Classifies one photo: bin decision, confidence, probabilities of all six classes and a Grad-CAM heatmap |
| Batch sort | Classifies every image in a folder and lists the results |
| Review queue | Items below the confidence threshold are not sorted automatically; a staff member checks them and confirms the correct material |
| Dashboard | Live statistics: items per bin, items per day, confidence distribution, detected materials |
| History | All stored records with filters and CSV export |
| System | Confidence threshold (default 70%), database and model information |

Items whose top-class probability is below the threshold are sent to the review queue instead of a bin. This keeps uncertain predictions, such as images that look very different from the training data, under human control.

To load a folder of images into the database before a session (already stored images are skipped):

```
python src/seed_database.py path\to\folder
python src/seed_database.py --test-split      # the 380 held-out test images from splits/split.csv
```

Tkinter and sqlite3 are part of the standard Python installation, so the application needs no extra libraries. The database and any loaded photos stay in `data/`, which is not stored on GitHub.

## Sample inputs and outputs

`samples/` contains one test image per class, taken from the test split:

| File | True class | CNN prediction |
|---|---|---|
| `cardboard_example.jpg` | cardboard | cardboard (1.00) |
| `glass_example.jpg` | glass | glass (0.99) |
| `metal_example.jpg` | metal | metal (1.00) |
| `paper_example.jpg` | paper | paper (1.00) |
| `plastic_example.jpg` | plastic | plastic (0.97) |
| `trash_example.jpg` | trash | trash (1.00) |

- `samples/demo_outputs.txt`: full `predict.py` output for all six images
- `samples/gradcam_glass_example.png`: Grad-CAM heatmap for the glass example

To run the demo on all samples (PowerShell):

```
Get-ChildItem samples\*.jpg | ForEach-Object { python src/predict.py $_.FullName }
```

## Reproducing the results

Run the steps in this order from the project folder:

```
python src/prepare_data.py                 # 1. split -> splits/split.csv (random_state=42)
python src/baseline_svm.py                 # 2. SVM baseline -> results/svm_*
#                                            3. CNN: run notebooks/train_cnn.ipynb in Google Colab
#                                               -> results/cnn_test_predictions.csv, cnn_info.json, model file
python src/evaluate.py results/svm_test_predictions.csv results/cnn_test_predictions.csv   # 4. metrics
python src/compare_examples.py             # 5. per-image comparison, McNemar test, example figure
```

**Notes on reproducibility**
- `splits/split.csv` is already in the repository. Both models use it, so step 1 is only needed to recreate it. With `random_state=42` it produces the same split.
- **SVM:** C and gamma are chosen on the validation set only. The final model is retrained on train + val and tested once on the test set.
- **CNN:** trained on the training set only, because the validation set is used for early stopping. The notebook downloads `split.csv` from this repository and uses `tf.keras.utils.set_random_seed(42)`. GPU training is not fully deterministic, so a rerun can give slightly different numbers.
- The test set was used only for the final evaluation of both models, never for tuning.

## Methods in short

**Baseline:** each image is resized to 128×128. An HSV color histogram (8×8×8 = 512 values) and HOG features (9 orientations, 16×16 cells, 2×2 blocks) give 2,276 features in total. These are standardized and classified with an RBF-kernel SVM. The best setting, C = 10 and gamma = 0.0001, was chosen by validation macro F1.

**CNN:** EfficientNetB0 pretrained on ImageNet, input 224×224, with a new head (global average pooling, dropout 0.3, 6-class softmax). Augmentation is applied to training images only: horizontal flip, rotation, zoom and brightness. Training has two stages:
1. Frozen base, Adam with learning rate 1e-3, 15 epochs.
2. Last 20 layers unfrozen, BatchNorm layers kept frozen, Adam with learning rate 1e-5, 15 epochs.

Early stopping monitors validation loss.

## Acknowledgements

- Dataset: G. Thung and M. Yang, TrashNet, https://github.com/garythung/trashnet
- Pretrained EfficientNetB0 weights (ImageNet) from Keras Applications
- Libraries: TensorFlow/Keras, scikit-learn, scikit-image, OpenCV, pandas, NumPy, SciPy, Matplotlib
