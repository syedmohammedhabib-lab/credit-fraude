# Credit Card Fraud Detection

A machine learning project that compares several classification models and deploys the strongest model through a Streamlit web application. The system identifies potentially fraudulent credit card transactions using PCA-transformed features, transaction time, and transaction amount.

## Project Overview

The training pipeline performs exploratory analysis, preprocessing, model training, evaluation, and artifact generation. It compares:

- Logistic Regression
- Decision Tree
- Random Forest
- Histogram-based Gradient Boosting

The training script removes duplicate records and uses class-balanced training. Models are compared primarily with precision-recall area under the curve (PR-AUC), which is more informative than accuracy for highly imbalanced fraud datasets.

## Best Model

The pre-generated artifacts use the **Random Forest** model because it achieved the highest PR-AUC.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.8846 | 0.7263 | 0.7977 | 0.9722 | 0.7966 |
| Gradient Boosting | 0.4783 | 0.8105 | 0.6016 | 0.9577 | 0.7190 |
| Logistic Regression | 0.0564 | 0.8737 | 0.1059 | 0.9657 | 0.6719 |
| Decision Tree | 0.0683 | 0.8316 | 0.1262 | 0.9148 | 0.4696 |

Results may vary when retraining with a different dataset or environment.

## Dataset

This project is made from the Kaggle **Credit Card Fraud Detection** dataset:

`dataset/creditcard.csv`https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
please download the csv and move it into dataset

The dataset contains anonymized PCA features `V1` through `V28`, `Time`, `Amount`, and `Class` (`0 = normal`, `1 = fraud`). Download the dataset from Kaggle and place `creditcard.csv` in the `dataset` directory before running the training script.

> This project does not redistribute the dataset. Kaggle or the dataset provider may require acceptance of its terms.

## Project Structure

```text
.
|-- app.py
|-- README.md
|-- requirements.txt
|-- .gitignore
`-- dataset/
    |-- creditcard.csv
    |-- train.py
    `-- outputS/
        |-- model.joblib
        |-- features.joblib
        |-- model_comparison.csv
        |-- 01_eda.png
        |-- 02_roc_pr_curves.png
        |-- 03_feature_importance.png
        `-- cm_*.png
```

## Requirements

- Windows 10/11 or another supported operating system
- Python 3.11 or newer
- A virtual environment is recommended

Install dependencies:

```powershell
py -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train the Models

From the project root:

```powershell
python dataset/train.py
```

This command:

1. https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (load creditcard.csv)
2. Removes duplicate rows.
3. Scales `Time` and `Amount` with `RobustScaler`.
4. Creates a stratified 80/20 train-test split.
5. Trains and evaluates four classifiers.
6. Generates plots and `dataset/outputS/model_comparison.csv`.
7. Saves the highest PR-AUC model and feature list.

Generated model artifacts will be written to `dataset/outputS/`.

## Run the Streamlit App

```powershell
streamlit run app.py
```

The app will open at a local URL such as `http://localhost:8501`.

To make a prediction:

1. Enter the transaction time and amount.
2. Adjust the fraud probability threshold if needed.
3. Enter PCA values `V1` through `V28` when available.
4. Select **Predict**.

Unknown PCA values should remain at `0.0`. A lower threshold is more cautious and may increase false positives.

## Evaluation

The test set is stratified so that both classes remain represented. The reported metrics are:

- **Precision:** Fraud predictions that are actually fraud.
- **Recall:** Actual fraud cases detected by the model.
- **F1:** Balance between precision and recall.
- **ROC-AUC:** Ranking quality across all thresholds.
- **PR-AUC:** Precision-recall tradeoff, especially useful for rare fraud cases.

For fraud detection, recall and PR-AUC are important, but the best threshold depends on operational costs and the acceptable false-positive rate.

## Example Prediction

```text
Time = 0
Amount = 100.00
V1-V28 = 0.0
Threshold = 0.50
```

The app returns both a label and an estimated fraud probability. This is an experimental decision-support tool, not proof of fraud or a substitute for human review.

## Reproducibility

The training script uses random state `42` and saves the selected model and ordered feature list with `joblib`. Generated plots and the model comparison table are stored in `dataset/outputS/`.
