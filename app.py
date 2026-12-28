
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import traceback
import sys
import sklearn


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bad Debt Prediction System",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Bad Debt Prediction System")
st.caption("Customer Credit Risk Assessment")
st.divider()

st.write("Python:", sys.executable)
st.write("Scikit-learn:", sklearn.__version__)
st.write("Joblib:", joblib.__version__)
st.write("NumPy:", np.__version__)


# ==========================================
# 2. FILE PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "credit_risk_feature_engineered.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "deployment_model.joblib"
)

BOOTSTRAP_DIR = os.path.join(
    BASE_DIR, "bootstrap_models"
)


# ==========================================
# 3. LOAD CUSTOMER DATA
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    artifact = joblib.load(MODEL_PATH)

    if isinstance(artifact, dict):

        model = artifact.get("model")

        if model is None:
            model = artifact.get("pipeline")

        if model is None:
            model = artifact.get("best_model")

        if model is None:
            raise ValueError(
                "Model not found in saved artifact."
            )

        threshold = artifact.get("threshold", 0.5)

        feature_columns = artifact.get("feature_columns")

        if feature_columns is None:
            feature_columns = artifact.get("features")

        if feature_columns is None:
            feature_columns = artifact.get("feature_names")

        interval_method = artifact.get("interval_method")

    else:

        model = artifact
        threshold = 0.5
        interval_method = None

        if hasattr(model, "feature_names_in_"):
            feature_columns = list(model.feature_names_in_)
        else:
            feature_columns = None

    return model, threshold, feature_columns, interval_method


# ==========================================
# 5. IDENTIFY MODEL INPUT FEATURES
# ==========================================

def get_feature_columns(model, saved_features):

    if saved_features is not None:
        return list(saved_features)

    if hasattr(model, "named_steps"):

        preprocessor = model.named_steps.get("preprocessor")

        if (
            preprocessor is not None
            and hasattr(preprocessor, "feature_names_in_")
        ):
            return list(preprocessor.feature_names_in_)

    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    raise ValueError(
        "Could not retrieve the model's training feature names. "
        "Save the feature names with the model artifact."
    )


# ==========================================
# 6. CUSTOMER INFORMATION MAPPING
# ==========================================

DISPLAY_FIELDS = {

    "Credit Score": "score_cr22",

    "Number of Active Accounts": "open_acct_cr22",

    "Number of Defaults": "default_cnt_cr22",

    "Credit Enquiries (12 months)": "enquiry_cnt_12m_cr22",

    "Employment Years": "employment_years",

}


# ==========================================
# 7. IDENTIFY BAD DEBT CLASS
# ==========================================

def get_final_estimator(model):

    if hasattr(model, "named_steps"):
        return list(model.named_steps.values())[-1]

    return model


def get_bad_class(model):

    estimator = get_final_estimator(model)

    if not hasattr(estimator, "classes_"):
        raise ValueError(
            "The final estimator does not expose classes_."
        )

    classes = list(estimator.classes_)

    for value in classes:

        if str(value).strip().lower() in [
            "bad",
            "1",
            "default",
            "bad debt"
        ]:
            return value

    raise ValueError(
        f"Could not identify the Bad Debt class. "
        f"Model classes found: {classes}. "
        "Check which target value represents bad debt."
    )


def get_estimator_classes(estimator):

    final_estimator = get_final_estimator(estimator)

    if hasattr(final_estimator, "classes_"):
        return list(final_estimator.classes_)

    raise ValueError(
        "A bootstrap model does not expose fitted class labels."
    )


# ==========================================
# 8. DISPLAY CUSTOMER INFORMATION
# ==========================================

def display_customer(customer):

    st.subheader("2. Customer Information")

    information = []

    for label, column in DISPLAY_FIELDS.items():

        if column in customer.index:

            value = customer[column]

            if pd.isna(value):
                value = "Not available"

        else:
            value = "Not available in dataset"

        information.append({

            "Customer Information": label,

            "Value": value

        })

    information_df = pd.DataFrame(information)

    st.table(information_df)


# ==========================================
# 9. BOOTSTRAP PREDICTION INTERVAL
# ==========================================

def calculate_bootstrap_interval(
    X_customer,
    bad_class,
    bootstrap_dir
):

    if not os.path.isdir(bootstrap_dir):
        raise FileNotFoundError(
            f"Bootstrap folder not found: {bootstrap_dir}"
        )

    bootstrap_files = sorted([

        os.path.join(bootstrap_dir, filename)

        for filename in os.listdir(bootstrap_dir)

        if filename.lower().endswith(".joblib")

    ])

    if len(bootstrap_files) < 2:

        raise ValueError(
            f"At least two bootstrap models are required. "
            f"Found: {len(bootstrap_files)}"
        )

    bootstrap_probabilities = []

    progress_bar = st.progress(0)

    progress_text = st.empty()

    for i, bootstrap_file in enumerate(bootstrap_files):

        progress_text.write(
            f"Processing bootstrap model "
            f"{i + 1} of {len(bootstrap_files)}..."
        )

        bootstrap_model = None

        try:

            # Load one model at a time.
            bootstrap_model = joblib.load(bootstrap_file)

            if not hasattr(bootstrap_model, "predict_proba"):

                raise ValueError(
                    f"{os.path.basename(bootstrap_file)} "
                    "does not support predict_proba()."
                )

            bootstrap_classes = get_estimator_classes(
                bootstrap_model
            )

            if bad_class not in bootstrap_classes:

                raise ValueError(
                    f"Bad-debt class {bad_class!r} "
                    f"not found in {bootstrap_file}. "
                    f"Classes: {bootstrap_classes}"
                )

            bad_index = bootstrap_classes.index(bad_class)

            probabilities = bootstrap_model.predict_proba(
                X_customer
            )[0]

            bootstrap_probabilities.append(
                float(probabilities[bad_index])
            )

        finally:

            if bootstrap_model is not None:
                del bootstrap_model

        progress_bar.progress(
            (i + 1) / len(bootstrap_files)
        )

    if len(bootstrap_probabilities) < 2:
        raise ValueError(
            "Insufficient bootstrap predictions."
        )

    lower_bound = np.percentile(
        bootstrap_probabilities, 2.5
    )

    upper_bound = np.percentile(
        bootstrap_probabilities, 97.5
    )

    progress_text.success(
        f"Successfully processed "
        f"{len(bootstrap_probabilities)} bootstrap models."
    )

    return lower_bound, upper_bound, len(bootstrap_probabilities)


# ==========================================
# 10. MAIN APPLICATION
# ==========================================

if not os.path.exists(DATA_PATH):

    st.error(f"Dataset not found: {DATA_PATH}")

    st.info(
        "Place credit_risk_feature_engineered.csv "
        "in the same folder as app.py."
    )

elif not os.path.exists(MODEL_PATH):

    st.error(f"Model not found: {MODEL_PATH}")

    st.info(
        "Place deployment_model.joblib "
        "in the same folder as app.py."
    )

else:

    try:

        # Load dataset and trained model.
        data = load_data()

        model, threshold, saved_features, interval_method = (
            load_model()
        )

        # Check customer ID column.
        if "customer" not in data.columns:

            raise ValueError(
                "Dataset does not contain a 'customer' column."
            )

        feature_columns = get_feature_columns(
            model,
            saved_features
        )

        # ==================================
        # 11. CUSTOMER ID INPUT
        # ==================================

        st.subheader("1. Enter Customer ID")

        customer_id = st.text_input(
            "Customer ID",
            placeholder="Enter customer ID"
        )

        if st.button(
            "Fetch Customer Details",
            type="primary"
        ):

            if not customer_id.strip():

                st.warning(
                    "Please enter a Customer ID."
                )

            else:

                customer_records = data[

                    data["customer"].astype(str)
                    == customer_id.strip()

                ]

                if customer_records.empty:

                    st.error(
                        "Customer ID not found."
                    )

                elif len(customer_records) > 1:

                    st.error(
                        "Multiple records found for this Customer ID. "
                        "Please resolve duplicate customer records."
                    )

                else:

                    customer = customer_records.iloc[0]

                    st.success(
                        "Customer record found!"
                    )

                    st.divider()

                    # ==================================
                    # 12. CUSTOMER INFORMATION
                    # ==================================

                    display_customer(customer)

                    st.divider()

                    # ==================================
                    # 13. PREPARE MODEL FEATURES
                    # ==================================

                    st.subheader(
                        "3. Preparing Model Features"
                    )

                    missing_features = [

                        col for col in feature_columns

                        if col not in data.columns

                    ]

                    if missing_features:

                        st.error(
                            "Missing model features: "
                            + ", ".join(missing_features)
                        )

                        st.stop()

                    X_customer = pd.DataFrame(

                        [customer[feature_columns].to_dict()],

                        columns=feature_columns

                    )

                    if X_customer.isnull().all(axis=1).any():

                        st.error(
                            "All model features are missing "
                            "for this customer."
                        )

                        st.stop()

                    st.success(
                        f"Model input prepared successfully: "
                        f"{len(feature_columns)} features."
                    )

                    # ==================================
                    # 14. RAW RISK SCORE
                    # ==================================

                    st.subheader(
                        "4. Raw Risk Score"
                    )

                    if not hasattr(model, "predict_proba"):

                        raise ValueError(
                            "The saved model does not support "
                            "predict_proba()."
                        )

                    bad_class = get_bad_class(model)

                    classes = list(
                        get_estimator_classes(model)
                    )

                    if bad_class not in classes:

                        raise ValueError(
                            "Bad-debt class not found in model classes."
                        )

                    bad_index = classes.index(bad_class)

                    probabilities = model.predict_proba(
                        X_customer
                    )[0]

                    risk_score = float(
                        probabilities[bad_index]
                    )

                    st.metric(
                        "Probability of Bad Debt",
                        f"{risk_score:.2%}"
                    )

                    st.progress(risk_score)

                    st.divider()

                    # ==================================
                    # 15. BOOTSTRAP UNCERTAINTY INTERVAL
                    # ==================================

                    st.subheader(
                        "5. Bootstrap Prediction Interval"
                    )

                    try:

                        lower_bound, upper_bound, n_models = (
                            calculate_bootstrap_interval(
                                X_customer,
                                bad_class,
                                BOOTSTRAP_DIR
                            )
                        )

                        st.divider()

                        col1, col2 = st.columns(2)

                        with col1:

                            st.metric(
                                "95% Bootstrap Lower Bound",
                                f"{lower_bound:.2%}"
                            )

                        with col2:

                            st.metric(
                                "95% Bootstrap Upper Bound",
                                f"{upper_bound:.2%}"
                            )

                        st.write(
                            "**Estimated 95% Bootstrap "
                            "Prediction Interval:**"
                        )

                        st.success(
                            f"{lower_bound:.2%} – "
                            f"{upper_bound:.2%}"
                        )

                        st.caption(
                            f"Based on {n_models} bootstrap models. "
                            "This interval summarizes variation "
                            "across the saved bootstrap models. "
                            "It is an empirical model-uncertainty "
                            "interval, not a guarantee of statistical "
                            "coverage."
                        )

                    except Exception as bootstrap_error:

                        st.error(
                            "Could not calculate the bootstrap interval: "
                            f"{repr(bootstrap_error)}"
                        )

                        st.write(
                            "The main model prediction is still available."
                        )

                        st.write(
                            f"Risk probability: {risk_score:.2%}"
                        )

                    st.divider()

                    # ==================================
                    # 16. FINAL VERDICT
                    # ==================================

                    st.subheader(
                        "6. Final Verdict"
                    )

                    if risk_score >= float(threshold):

                        st.error(
                            "BAD DEBT"
                        )

                        st.write(
                            "The predicted bad-debt probability "
                            "meets or exceeds the classification threshold."
                        )

                    else:

                        st.success(
                            "GOOD DEBT"
                        )

                        st.write(
                            "The predicted bad-debt probability "
                            "is below the classification threshold."
                        )

                    st.caption(
                        f"Classification threshold: "
                        f"{float(threshold):.2f}"
                    )

    except Exception as error:

        st.error(
            f"Application error: {error}"
        )

        st.info(
            "Check the model file, feature names, "
            "dataset compatibility, and installed package versions."
        )

        st.code(
            traceback.format_exc()
        )

        print(
            traceback.format_exc()
        )
