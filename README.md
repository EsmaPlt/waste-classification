# Recyclable Waste Classification Using Transfer Learning

SENG435 Introduction to Digital Image Processing - course project
Esma Hatun Polat (22050911006), Ceyda Erginyürek (22050911001)

Classifies waste images into six classes (cardboard, glass, metal, paper, plastic, trash).
Compares EfficientNetB0 transfer learning with an HSV color histogram + HOG + SVM baseline.

## Setup
```
pip install -r requirements.txt
```

## Dataset
TrashNet (Thung & Yang): https://github.com/garythung/trashnet
Download `dataset-resized.zip`, unzip it into `data/` so the folders are `data/dataset-resized/<class>/`.

## Run
```
python src/prepare_data.py          # creates splits/split.csv (shared split)
python src/baseline_svm.py          # baseline -> results/svm_test_predictions.csv
# CNN: notebooks/train_cnn.ipynb    -> results/cnn_test_predictions.csv
python src/evaluate.py results/svm_test_predictions.csv results/cnn_test_predictions.csv
```

(to be completed: hardware, library versions, model weights link, demo command)
