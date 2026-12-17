
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FraudGuard AI | Fraud Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. PREMIUM DARK THEME
# ==========================================

NAVY = "#0B1120"
CARD = "#17243B"
BLUE = "#3B82F6"
RED = "#F87171"
GREEN = "#34D399"
TEXT = "#F1F5F9"
MUTED = "#A8B5CA"
BORDER = "#2B3C58"

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stMain"] {
    background-color: #0B1120;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #111C32;
    border-right: 1px solid #263550;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0 !important;
}

/* Main titles */
.main-title {
    color: #FFFFFF;
    font-size: 35px;
    font-weight: 800;
    margin-bottom: 5px;
}

.subtitle {
    color: #A8B5CA;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #FFFFFF;
    font-size: 22px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 15px;
}

/* KPI cards */
div[data-testid="stMetric"] {
    background: #17243B;
    border: 1px solid #2B3C58;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.20);
}

div[data-testid="stMetricLabel"] {
    color: #A8B5CA !important;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-weight: 800;
}

div[data-testid="stMetricDelta"] {
    color: #34D399 !important;
}

/* Text */
.stMarkdown p,
.stMarkdown li {
    color: #DCE5F2;
}

h1, h2, h3, h4 {
    color: #FFFFFF !important;
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
[data-baseweb="select"] > div {
    background-color: #17243B !important;
    color: #FFFFFF !important;
    border-color: #2B3C58 !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #17243B;
    border: 1px dashed #3B82F6;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stFileUploader"] * {
    color: #E2E8F0 !important;
}

/* Buttons */
div.stButton > button {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
    border: 1px solid #60A5FA;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background-color: #17243B;
}

/* Dividers */
hr {
    border-color: #2B3C58;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. MODEL LOADING
# ==========================================

MODEL_PATH = "models/fraud_detection_model.pkl"
SCALER_PATH = "models/scaler.pkl"
CONFIG_PATH = "models/model_config.pkl"


@st.cache_resource
def load_models():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    config = joblib.load(CONFIG_PATH)
    return model, scaler, config


st.sidebar.markdown("# 🛡️ FraudGuard AI")
st.sidebar.caption("INTELLIGENT FRAUD ANALYTICS")
st.sidebar.divider()

if not all(os.path.exists(p) for p in [
    MODEL_PATH, SCALER_PATH, CONFIG_PATH
]):
    st.error("Model files are missing. Check your models folder.")
    st.stop()

try:
    model, scaler, config = load_models()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

model_name = config.get("model_name", "ML Model")
threshold = config.get("threshold", 0.5)
feature_columns = config.get("feature_columns", [])

if "Time" not in feature_columns or "Amount" not in feature_columns:
    st.error("Model configuration must contain Time and Amount features.")
    st.stop()


# ==========================================
# 4. COMMON FUNCTIONS
# ==========================================

def prepare_features(data):

    missing = set(feature_columns) - set(data.columns)

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    X = data[feature_columns].copy()

    if X.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains invalid numeric values.")

    X[["Time", "Amount"]] = scaler.transform(
        X[["Time", "Amount"]]
    )

    return X


def predict_transactions(data):

    X = prepare_features(data)

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    results = data.copy()

    results["Fraud Probability (%)"] = (
        probabilities * 100
    ).round(2)

    results["Prediction"] = np.where(
        predictions == 1,
        "Fraud",
        "Legitimate"
    )

    return results


def show_kpis(total, fraud, legitimate):

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Fraud Transactions", f"{fraud:,}")
    c3.metric("Legitimate Transactions", f"{legitimate:,}")


def show_distribution_chart(data, title):

    counts = data["Prediction"].value_counts().reset_index()
    counts.columns = ["Transaction Type", "Count"]

    fig = px.pie(
        counts,
        names="Transaction Type",
        values="Count",
        hole=0.65,
        color="Transaction Type",
        color_discrete_map={
            "Fraud": RED,
            "Legitimate": GREEN
        },
        title=title
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    fig.update_layout(
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, size=13),
        title_font=dict(size=18, color=TEXT),
        legend_title_text="Transaction Type",
        margin=dict(t=60, b=25, l=20, r=20)
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# DISPLAY RESULTS TABLE - OPTIMIZED VERSION
# ==========================================

def show_results_table(results):

    st.markdown("### Detailed Transaction Results")

    st.caption(
        f"Displaying first 100 transactions out of "
        f"{len(results):,} total transactions. "
        "Download the complete report below."
    )

    # Display only first 100 rows to prevent rendering errors
    display_data = results.head(100).copy()

    # Highlight fraud and legitimate predictions
    def color_prediction(value):

        if value == "Fraud":
            return (
                "background-color: #4B202B;"
                "color: #FCA5A5;"
                "font-weight: bold"
            )

        return (
            "background-color: #12382F;"
            "color: #6EE7B7;"
            "font-weight: bold"
        )

    # Apply styling only to the smaller displayed dataset
    styled = display_data.style.map(
        color_prediction,
        subset=["Prediction"]
    )

    # Display optimized table
    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True
    )



def chart_layout(fig, title=None):

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color=TEXT)),
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, size=13),
        xaxis=dict(
            gridcolor=BORDER,
            zerolinecolor=BORDER
        ),
        yaxis=dict(
            gridcolor=BORDER,
            zerolinecolor=BORDER
        ),
        margin=dict(t=65, b=35, l=35, r=25),
        legend=dict(
            bgcolor=CARD,
            font=dict(color=TEXT)
        )
    )

    return fig


# ==========================================
# 5. NAVIGATION
# ==========================================

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard Overview",
        "Fraud Prediction",
        "Batch Analysis",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### MODEL INFORMATION")
st.sidebar.caption(f"Model: {model_name}")
st.sidebar.caption(f"Threshold: {threshold:.2f}")
st.sidebar.success("Model Loaded Successfully")


# ==========================================
# 6. DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard Overview":

    st.markdown(
        '<div class="main-title">Fraud Analytics Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Monitor transaction patterns and explore credit card fraud data.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Dataset Overview</div>',
        unsafe_allow_html=True
    )

    file = st.file_uploader(
        "Upload your original creditcard.csv dataset",
        type=["csv"],
        key="overview"
    )

    if file is not None:

        df = pd.read_csv(file)

        if "Class" not in df.columns:
            st.error("Dataset must contain a Class column.")
            st.stop()

        total = len(df)
        fraud = int((df["Class"] == 1).sum())
        legitimate = int((df["Class"] == 0).sum())

        show_kpis(total, fraud, legitimate)

        fraud_rate = (fraud / total * 100) if total else 0

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Transaction Distribution")

            counts = pd.DataFrame({
                "Type": ["Legitimate", "Fraud"],
                "Count": [legitimate, fraud]
            })

            fig = px.pie(
                counts,
                names="Type",
                values="Count",
                hole=0.65,
                color="Type",
                color_discrete_map={
                    "Legitimate": GREEN,
                    "Fraud": RED
                }
            )

            fig.update_layout(
                paper_bgcolor=CARD,
                plot_bgcolor=CARD,
                font=dict(color=TEXT),
                legend=dict(font=dict(color=TEXT)),
                margin=dict(t=30, b=20, l=20, r=20)
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:

            st.markdown("### Fraud vs Legitimate")

            fig = px.bar(
                counts,
                x="Type",
                y="Count",
                color="Type",
                color_discrete_map={
                    "Legitimate": GREEN,
                    "Fraud": RED
                },
                text="Count"
            )

            fig.update_traces(
                textposition="outside"
            )

            fig = chart_layout(fig, "Transaction Count")

            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        st.markdown("### Transaction Amount Analysis")

        if "Amount" in df.columns:

            fig = px.histogram(
                df,
                x="Amount",
                color="Class",
                nbins=60,
                opacity=0.85,
                color_discrete_map={
                    0: GREEN,
                    1: RED
                },
                labels={
                    "Class": "Transaction Class",
                    "Amount": "Transaction Amount"
                }
            )

            fig = chart_layout(fig, "Transaction Amount Distribution")

            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Fraud Statistics")

        c1, c2 = st.columns(2)

        c1.metric("Fraud Percentage", f"{fraud_rate:.3f}%")
        c2.metric("Legitimate Percentage", f"{100 - fraud_rate:.3f}%")

        st.markdown("---")
        st.markdown("### Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("Upload your original creditcard.csv file to view analytics.")

        st.markdown("### System Status")

        c1, c2 = st.columns(2)

        c1.metric("Machine Learning Model", "Active")
        c2.metric("Prediction Threshold", f"{threshold:.2f}")


# ==========================================
# 7. FRAUD PREDICTION
# ==========================================

elif page == "Fraud Prediction":

    st.markdown(
        '<div class="main-title">Fraud Detection</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Predict suspicious transactions using your trained machine learning model.</div>',
        unsafe_allow_html=True
    )

    st.warning(
        "Upload a CSV containing all original model features. "
        "V1–V28 are anonymized PCA features."
    )

    file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        key="prediction"
    )

    if file is not None:

        data = pd.read_csv(file)

        try:

            results = predict_transactions(data)

            fraud = int((results["Prediction"] == "Fraud").sum())
            legitimate = len(results) - fraud

            show_kpis(len(results), fraud, legitimate)

            st.markdown("---")
            st.markdown("### Prediction Distribution")

            show_distribution_chart(
                results,
                "Predicted Transaction Categories"
            )

            st.markdown("### Prediction Results")

            show_results_table(results)

            st.download_button(
                "Download Prediction Report",
                results.to_csv(index=False),
                file_name="fraud_prediction_report.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")


# ==========================================
# 8. BATCH ANALYSIS
# ==========================================

elif page == "Batch Analysis":

    st.markdown(
        '<div class="main-title">Batch Transaction Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Analyse multiple transactions and identify potential fraud in one operation.</div>',
        unsafe_allow_html=True
    )

    file = st.file_uploader(
        "Upload transaction CSV for batch analysis",
        type=["csv"],
        key="batch"
    )

    if file is not None:

        data = pd.read_csv(file)

        try:

            results = predict_transactions(data)

            fraud = int((results["Prediction"] == "Fraud").sum())
            legitimate = len(results) - fraud

            show_kpis(len(results), fraud, legitimate)

            st.markdown("---")

            col1, col2 = st.columns(2)

            with col1:

                show_distribution_chart(
                    results,
                    "Fraud and Legitimate Transactions"
                )

            with col2:

                st.markdown("### Fraud Probability Distribution")

                fig = px.histogram(
                    results,
                    x="Fraud Probability (%)",
                    nbins=30,
                    color="Prediction",
                    color_discrete_map={
                        "Fraud": RED,
                        "Legitimate": GREEN
                    }
                )

                fig = chart_layout(
                    fig,
                    "Fraud Probability Distribution"
                )

                st.plotly_chart(fig, use_container_width=True)

            st.markdown("---")
            st.markdown("### Detailed Transaction Results")

            show_results_table(results)

            st.download_button(
                "Download Batch Analysis Report",
                results.to_csv(index=False),
                file_name="batch_fraud_report.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(f"Batch analysis error: {e}")


# ==========================================
# 9. ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About FraudGuard AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">An intelligent machine learning system for credit card fraud detection.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Project Overview")

    st.write(
        "FraudGuard AI is a machine learning-based credit card "
        "fraud detection application. It analyses transaction "
        "features and estimates the probability that a transaction "
        "is fraudulent."
    )

    st.markdown("### Technologies Used")

    c1, c2, c3 = st.columns(3)

    c1.metric("Language", "Python")
    c2.metric("ML Framework", "Scikit-learn / XGBoost")
    c3.metric("Dashboard", "Streamlit")

    st.markdown("### Machine Learning Model")

    st.write(f"Selected Model: **{model_name}**")
    st.write(f"Decision Threshold: **{threshold:.2f}**")

    st.info(
        "This application is a portfolio demonstration. "
        "Predictions should not be treated as confirmed bank fraud "
        "decisions or used as the sole basis for blocking payments."
    )


# ==========================================
# 10. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#A8B5CA;
        padding:15px;
        line-height:1.8;
    ">
        <b style="color:#FFFFFF;font-size:18px;">🛡️ FraudGuard AI</b><br>
        Intelligent Credit Card Fraud Detection System<br>
        <small>Powered by Machine Learning | Python | Streamlit | Plotly</small>
    </div>
    """,
    unsafe_allow_html=True
)
