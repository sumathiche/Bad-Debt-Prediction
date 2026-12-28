# Bad Debt Prediction System

## Project Overview

The Bad Debt Prediction System is a Machine Learning-based application designed to assess customer credit risk and predict the likelihood of bad debt.

The application uses a trained Machine Learning model and a Streamlit interface to generate customer-level predictions using Customer ID.

## Key Features

- Customer ID-based credit risk assessment.
- Machine Learning-based bad debt prediction.
- Prediction probability and confidence intervals.
- Bootstrap-based model predictions using 100 bootstrap models.
- Interactive Streamlit dashboard.
- Customer-level prediction results.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Joblib
- Streamlit

## Project Structure

```text
Bad_Debt_ML/
│
├── app.py
├── requirements.txt
├── Procfile
├── .gitignore
├── README.md
│
├── deployment_model.joblib
│
├── credit_risk_feature_engineered.csv
│
└── bootstrap_models/
    └── Bootstrap model files
```

*Note: The actual filenames and storage locations may vary.*

## Application Deployment

The application is designed for deployment using Railway.

Deployment architecture:

1. Model development and training using Jupyter Notebook.
2. Streamlit application development using VS Code.
3. Source code management using GitHub.
4. Model artifact storage using Railway Volumes.
5. Cloud deployment using Railway.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd Bad_Debt_ML
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application Locally

```bash
streamlit run app.py
```

## Model Artifacts

The application uses:

- A trained Machine Learning model.
- 100 bootstrap models for prediction uncertainty estimation.

Large model artifacts are stored separately from the GitHub source repository and are intended to be accessed through Railway persistent storage.

## Deployment

The application can be deployed through Railway by connecting the GitHub repository and configuring the required environment, storage, and start command.

## Project Objective

To support customer credit risk assessment by identifying customers who may have a higher likelihood of bad debt through Machine Learning-based predictions.

---

**Project:** Bad Debt Prediction System  
**Framework:** Streamlit  
**Deployment Platform:** Railway