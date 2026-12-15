# 💳 Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using Python and scikit-learn. It covers data cleaning, exploratory analysis, feature scaling, handling extreme class imbalance with under-sampling, model training, and evaluation with fraud-appropriate metrics.

## 📊 Dataset

- **File:** `creditcard.csv` (not stored in this repo because of its size, ~144 MB)
- **Source:** [Credit Card Fraud Detection – Kaggle (ULB Machine Learning Group)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions by European cardholders over two days in September 2013
- **Features:**
  - `Time` – seconds elapsed since the first transaction
  - `V1`–`V28` – anonymized numeric features (PCA-transformed for confidentiality)
  - `Amount` – transaction amount
  - `Class` – target (`0` = legitimate, `1` = fraud)
- **Class imbalance:** only 492 frauds (≈ 0.17%) in 284,807 transactions
- **After removing 1,081 duplicate rows:** 283,726 transactions, of which 473 are fraud

### Setup the data
Download `creditcard.csv` from the Kaggle link is here:

```
[data/creditcard.csv](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
```

## 📁 Project Structure

```
credit-card-fraud-detection/
├── Credit_Card_Fraud_Detection.ipynb   # main notebook (outputs from the full dataset)
├── data/
│   └── README.md                       # download instructions (CSV is git-ignored)
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## 🔄 Workflow

1. **Load data** with pandas
2. **Inspect & clean** – shape, dtypes, missing values; remove 1,081 duplicate rows
3. **EDA** – summary statistics of `Amount`, correlation matrix
4. **Preprocessing** – feature/target split, stratified 75/25 train/test split (`random_state=42`), `StandardScaler` fitted on the training set only (no data leakage)
5. **Handle imbalance** – `RandomUnderSampler` applied to the **training set only**
6. **Model training**
   - **Version 1:** Logistic Regression (`max_iter=1000`) with fully balanced under-sampling (355 fraud : 355 legitimate)
   - **Version 2:** Random Forest (`random_state=42`) with `sampling_strategy=0.1` (355 fraud : 3,550 legitimate)
7. **Evaluation** – confusion matrix, accuracy, precision, recall, F1-score, ROC-AUC

## 📈 Results

Evaluated on the untouched test set: **70,932 transactions, 118 of them fraud**.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression (1:1 under-sampling) | 0.9566 | 0.0337 | 0.9068 | 0.0651 | 0.9743 |
| Random Forest (1:10 under-sampling) | 0.9987 | 0.5793 | 0.8051 | 0.6738 | 0.9742 |

Precision, recall and F1 are for the fraud class (`Class = 1`).

### Confusion matrices

| | Logistic Regression | Random Forest |
|---|---|---|
| True Negatives (legit correctly passed) | 67,750 | 70,745 |
| False Positives (legit flagged as fraud) | 3,064 | 69 |
| False Negatives (fraud missed) | 11 | 23 |
| True Positives (fraud caught) | 107 | 95 |

### Takeaways

- **Logistic Regression** catches the most fraud (≈ 91% recall) but flags over 3,000 genuine transactions, so only about 3% of its alerts are real fraud.
- **Random Forest** is far more practical: it catches ≈ 81% of fraud while keeping false alarms to 69, giving the best F1 (0.67) and precision (0.58).
- Both models reach a ROC-AUC of about 0.974, so they rank transactions similarly; the difference is in where the decision threshold lands after different amounts of under-sampling.
- **Accuracy is misleading** here: a model predicting "not fraud" every time would score about 99.8%. Focus on recall, precision and F1 for the fraud class.

## 🚀 Installation & Usage

```bash
git clone https://github.com/bhaktis04/credit-card-fraud-detection.git
cd credit-card-fraud-detection

python -m venv venv
venv\Scripts\activate           # Mac/Linux: source venv/bin/activate

pip install -r requirements.txt
jupyter notebook Credit_Card_Fraud_Detection.ipynb
```

The notebook reads the data from `data/creditcard.csv`. If you run it in Google Colab, upload `creditcard.csv` to the session and change the path to `/content/creditcard.csv`.

## ⚠️ Limitations

- Results come from a single train/test split, so exact numbers can vary with a different seed.
- Under-sampling discards most legitimate transactions; only 355 of the 212,000+ training legitimate rows are used by Logistic Regression.
- Default hyperparameters and the default 0.5 decision threshold were used with no tuning.

## 🔮 Future Improvements

- Try SMOTE or `class_weight="balanced"` instead of heavy under-sampling
- Tune hyperparameters with cross-validation (GridSearchCV / RandomizedSearchCV)
- Compare gradient boosting models (XGBoost, LightGBM)
- Evaluate with Precision-Recall curves and tune the decision threshold
- Add visualizations (class distribution, correlation heatmap, ROC and PR curves)
- Save the trained model with `joblib` and build a small Streamlit demo

## 🛠 Tech Stack

Python · pandas · NumPy · scikit-learn · imbalanced-learn · Jupyter Notebook

## 👤 Author

**bhaktis04** – [GitHub](https://github.com/bhaktis04)

## 📄 License

Released under the MIT License (see `LICENSE`). The dataset is provided by the ULB Machine Learning Group under the [Database Contents License (DbCL) v1.0](https://opendatacommons.org/licenses/dbcl/1-0/).
