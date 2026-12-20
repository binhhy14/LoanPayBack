# Loan Payback Prediction

**Credit-risk model that predicts whether a borrower will pay back a loan, served as a real-time web app.**

[**Live demo**](https://loanpayback.onrender.com/) · Python · LightGBM · XGBoost · CatBoost · Flask

> The live app runs on Render's free tier, so the first request after a quiet period can take up to a minute to wake the server.

## Results at a glance

| Metric (out-of-fold, 593,994 loans) | Value |
| --- | --- |
| ROC-AUC (final blend) | **0.9262** |
| Precision (paid back) | **94.5%** |
| Recall (paid back) | **89.6%** |
| F1 score | 0.920 |
| Accuracy | 87.6% |

Every number is an **out-of-fold** score from 5-fold stratified cross-validation: each loan is scored by a model that never saw it during training.

![ROC curve and confusion matrix](docs/roc_confusion_matrix.png)

*Left: ROC curve of the final blend with the chosen decision threshold (red). Right: confusion matrix at that threshold (class 1 = paid back).*

## How it works

```mermaid
flowchart LR
    A[Raw loan data<br/>593,994 rows] --> B[Cleaning &<br/>log transforms]
    B --> C[Feature engineering<br/>95 features]
    C --> D1[LightGBM]
    C --> D2[XGBoost]
    C --> D3[CatBoost]
    D1 --> E[Weighted blend<br/>SLSQP]
    D2 --> E
    D3 --> E
    E --> F[Threshold tuning<br/>Youden's J]
    F --> G[Flask API + web UI]
```

**1. Exploratory analysis** (`EDA.ipynb`): missing values, duplicates, distributions of every feature in train vs. test, the target balance, and payback rate by category.

**2. Preprocessing and features** (`Preprocessing.ipynb`), 95 features in total:

- **Skew correction:** `log1p` on highly skewed columns (`annual_income`, `debt_to_income_ratio`).
- **Affordability ratios:** loan-to-income, available income, estimated monthly payment, payment-to-income, total debt.
- **Credit features:** loan grade and sub-grade split into an ordinal `credit_rank`; credit scores bucketed into **FICO** and **VantageScore** tiers.
- **Interaction terms:** credit score × interest rate, income × credit score, debt × loan size, and similar.
- **K-fold target encoding:** the mean payback rate of each category, computed out-of-fold so the target never leaks into its own row.

**3. Modeling:** LightGBM, XGBoost and CatBoost, each trained with 5-fold stratified cross-validation.

| Model | Out-of-fold ROC-AUC |
| --- | --- |
| LightGBM | 0.92593 |
| CatBoost | 0.92590 |
| XGBoost | 0.92543 |
| **Blend (LGB + XGB + CAT)** | **0.92615** |

**4. Ensembling:** blend weights were searched with SLSQP (`scipy.optimize`) to maximize out-of-fold AUC. The three models were so close that the best weights stayed equal (1/3 each), and the blend still beat every single model.

**5. Decision threshold:** instead of the default 0.5, the threshold is chosen where TPR − FPR is largest (Youden's J), giving **0.789**.

**6. Deployment:** the three models, encoders, feature list and threshold are saved together in one `deploy_pipeline.pkl`, which the Flask app loads at startup.

## Web app and API

The web form takes 11 borrower fields (income, credit score, debt-to-income ratio, loan amount, interest rate, loan grade, purpose, employment, education, marital status, gender). The app runs the same feature pipeline as training and returns the blended probability.

`POST /predict` with a JSON body returns:

```json
{
  "probability": 0.91234,
  "prediction": 1,
  "threshold_used": 0.78908,
  "model_probabilities": {"lightgbm": 0.9101, "xgboost": 0.9142, "catboost": 0.9127}
}
```

(The numbers above are illustrative.)

## Run locally

```bash
git clone https://github.com/binhhy14/LoanPayBack.git
cd LoanPayBack
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                   # then open http://127.0.0.1:5000
```

Production runs with Gunicorn (`Procfile`: `web: gunicorn app:app`).

## Project structure

```text
LoanPayBack/
├── EDA.ipynb               # Exploratory data analysis
├── Preprocessing.ipynb     # Features, cross-validation, ensemble, threshold
├── app.py                  # Flask app: feature pipeline + /predict API
├── deploy_pipeline.pkl     # Trained models, encoders and threshold
├── templates/home.html     # Web form
├── static/                 # CSS and JavaScript
├── docs/                   # Figures for this README
├── requirements.txt
└── Procfile                # Render / Gunicorn entry point
```

## Notes

- The training data is not included in this repository. The notebooks expect the Kaggle competition files (`train.csv`, `test.csv`, `sample_submission.csv`) in the project folder.
- Scores are cross-validated on the training data. The model predicts payback for loans that look like the training data, and is a portfolio project, not financial advice.

## License

[Apache License 2.0](LICENSE)
