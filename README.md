# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using Python and scikit-learn. The project covers data cleaning, exploratory analysis, scaling, handling class imbalance, model training and evaluation.

## Dataset

- **File:** `creditcard.csv` (not stored in this repo because of its size, ~150 MB)
- **Source:** [Credit Card Fraud Detection – Kaggle (ULB Machine Learning Group)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions made by European cardholders over two days in September 2013
- **Features:**
  - `Time` – seconds elapsed since the first transaction
  - `V1`–`V28` – anonymized numeric features (PCA-transformed for confidentiality)
  - `Amount` – transaction amount
  - `Class` – target label (`0` = legitimate, `1` = fraud)
- **Class imbalance:** only 492 frauds (~0.17%) out of 284,807 transactions

### Setup the data
Download `creditcard.csv` from the Kaggle link above and place it in the `data/` folder:

```
data/creditcard.csv
```

## Project Structure

```
credit-card-fraud-detection/
├── Credit_Card_Fraud_Detection.ipynb   # main notebook
├── data/
│   └── creditcard.csv                  # download separately (git-ignored)
├── requirements.txt
├── .gitignore
└── README.md
```

## Workflow

1. **Load data** with pandas
2. **Inspect & clean** – check shape, dtypes, missing values; remove duplicate rows; drop rows with a missing `Class` label
3. **EDA** – summary statistics of `Amount`, correlation matrix
4. **Preprocessing** – feature/target split, stratified train/test split, `StandardScaler`
5. **Handle imbalance** – `RandomUnderSampler` from imbalanced-learn
6. **Model training**
   - Version 1: Logistic Regression (fully balanced undersampling)
   - Version 2: Random Forest (undersampling with `sampling_strategy=0.1`)
7. **Evaluation** – confusion matrix, accuracy, precision, recall, F1-score, ROC-AUC

## Installation

```bash
git clone https://github.com/<your-username>/credit-card-fraud-detection.git
cd credit-card-fraud-detection

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook Credit_Card_Fraud_Detection.ipynb
```

Update the data path in the notebook's load cell to match your setup:

```python
df = pd.read_csv("data/creditcard.csv")
```

## Important Note on Current Results

The saved notebook outputs were produced on a **truncated sample of the dataset (3,973 rows containing only 2 fraud cases)**, not the full 284,807-row file. As a result:

- The test set contained **no fraud cases**, so precision, recall, F1 and ROC-AUC are undefined / 0.
- The reported accuracy (98.6% for Logistic Regression, 100% for Random Forest) is **not meaningful** – a model that predicts "not fraud" for everything would score the same.
- Undersampling on 2 fraud cases leaves only 4 training rows.

To get valid results, re-run the notebook on the **full** `creditcard.csv` (492 frauds). For this dataset, accuracy is a misleading metric; focus on **Recall, Precision-Recall AUC and F1** for the fraud class.

## Suggested Improvements

- Run on the full dataset and update the results table below
- Try SMOTE or class weights (`class_weight="balanced"`) instead of heavy undersampling
- Scale `Time` and `Amount` only (V1–V28 are already PCA outputs)
- Compare more models (XGBoost, LightGBM) and tune with cross-validation
- Evaluate with Precision-Recall curves and threshold tuning

## Results

| Model | Precision | Recall | F1 | ROC-AUC |
|-------|-----------|--------|----|---------|
| Logistic Regression | _fill after full run_ | | | |
| Random Forest | _fill after full run_ | | | |

## Tech Stack

Python · pandas · NumPy · scikit-learn · imbalanced-learn · Jupyter Notebook

## License

This project is released under the MIT License. The dataset is provided by the ULB Machine Learning Group under the [Database Contents License (DbCL) v1.0](https://opendatacommons.org/licenses/dbcl/1-0/).
