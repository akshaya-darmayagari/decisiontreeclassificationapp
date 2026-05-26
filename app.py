import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# Page configuration
st.set_page_config(
    page_title="Apex Retention Suite",
    page_icon="🌳",
    layout="wide"
)

# Soft Ice Blue & Corporate Steel Blue Theme CSS (High Contrast, Dropdown safe)
st.markdown("""
<style>
/* App Main Container - Soft Ice Blue Background */
[data-testid="stAppViewContainer"] {
    background-color: #f0f5fa;
}

/* Sidebar background styling - Cool Steel Grey/Blue */
[data-testid="stSidebar"] {
    background-color: #e2ecf5;
    border-right: 1px solid #cbd5e1;
}

/* Base Headings and Text Color Configuration (Dark Slate for High Contrast on Light Background) */
h1, h2, h3, h4, h5, h6, .stMarkdown p, label, .stMetricValue, [data-testid="stHeader"] {
    color: #0f172a !important;
    font-family: 'Segoe UI', system-ui, sans-serif;
}

/* Header container with deep ocean blue border */
.hero-banner {
    background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
    padding: 35px;
    border-radius: 16px;
    border: 1px solid #cbd5e1;
    border-bottom: 4px solid #0284c7;
    box-shadow: 0px 10px 30px rgba(15, 23, 42, 0.05);
    margin-bottom: 30px;
    text-align: center;
}

.hero-banner h1 {
    color: #0369a1 !important;
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 36px;
    font-weight: 700;
    margin-bottom: 5px;
}

.hero-banner p {
    color: #475569 !important;
    font-size: 15px;
}

/* Styled metric card panels - Clean White Cards with slate borders */
div[data-testid="metric-container"] {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
}

/* Card panels for organizing inputs */
.input-card {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 20px;
}

/* DataFrame styling */
.stDataFrame {
    background-color: white !important;
    border-radius: 8px;
}

/* Main action buttons styled in Professional Blue gradient */
.stButton > button {
    background: linear-gradient(135deg, #0284c7, #0369a1);
    color: #ffffff !important;
    font-weight: 700;
    border-radius: 8px;
    padding: 12px 30px;
    border: none;
    cursor: pointer;
    box-shadow: 0px 4px 15px rgba(3, 105, 161, 0.2);
    transition: all 0.2s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0369a1, #1d4ed8);
    box-shadow: 0px 6px 20px rgba(3, 105, 161, 0.3);
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)

# Hero Banner
st.markdown("""
<div class="hero-banner">
    <h1>APEX CUSTOMER RETENTION PLATFORM</h1>
    <p>Decision Tree Intelligence System • Asset Protection & Risk Forecasting</p>
</div>
""", unsafe_allow_html=True)

# Load artifacts
try:
    model = pickle.load(open("models/dt_model.pkl", "rb"))
    scaler = pickle.load(open("models/scaler.pkl", "rb"))
except FileNotFoundError:
    st.error("Model artifacts not found. Please run model_training.py first to generate the pkl files.")
    st.stop()

# Load Dataset
try:
    df = pd.read_csv("data/Churn_Modelling.csv")
except FileNotFoundError:
    st.error("Dataset not found in data/Churn_Modelling.csv. Please place the file in the correct directory.")
    st.stop()

# Persistent model configurations displayed in the sidebar
with st.sidebar:
    st.markdown("### Model Diagnostics")
    st.info(f"**Split Criterion:** {model.criterion.upper()}")
    st.info(f"**Tree Depth:** {model.max_depth}")
    st.info(f"**Min Leaf Samples:** {model.min_samples_leaf}")
    st.info(f"**Min Split Samples:** {model.min_samples_split}")
    st.markdown("---")
    st.write("Designed for credit risk and retention operations teams.")

# Top horizontal navigation using Streamlit tabs for clean UX
tab_dashboard, tab_analytics, tab_diagnostics, tab_calculator = st.tabs([
    "📊 Executive Summary", 
    "🔎 Portfolio Analytics", 
    "⚙️ Decision Metrics", 
    "🔮 Risk Evaluator"
])

# ========================================
# TAB 1: EXECUTIVE SUMMARY
# ========================================
with tab_dashboard:
    st.subheader("Key Portfolio Indicators")
    churn_rate = df["Exited"].mean() * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Monitored Portfolio", f"{df.shape[0]:,}", help="Total customers analyzed")
    col2.metric("Features Analyzed", df.shape[1] - 4)
    col3.metric("Observed Churn", f"{churn_rate:.2f}%", delta=f"{churn_rate - 20.0:.2f}% vs Baseline", delta_color="inverse")
    col4.metric("Retention Efficiency", f"{100 - churn_rate:.2f}%")

    st.markdown("---")
    
    st.subheader("Recent Customer Activity Log")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Statistical Variance Summary")
    st.dataframe(df.describe(), use_container_width=True)

# ========================================
# TAB 2: PORTFOLIO ANALYTICS (EDA)
# ========================================
with tab_analytics:
    st.subheader("Interactive Feature Investigation")
    col_selector, col_chart = st.columns([1, 2])

    with col_selector:
        st.markdown("Select a feature profile to analyze its correlation against client churn status.")
        analysis_type = st.radio("Feature Type", ["Numerical Metrics", "Categorical Segments"])
        
        if analysis_type == "Numerical Metrics":
            selected_feature = st.selectbox("Metrics", ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"])
        else:
            selected_feature = st.selectbox("Segments", ["Geography", "Gender", "NumOfProducts", "HasCrCard", "IsActiveMember"])
            
    with col_chart:
        if analysis_type == "Numerical Metrics":
            fig, ax = plt.subplots(figsize=(8, 4), facecolor="#f0f5fa")
            ax.set_facecolor("#ffffff")
            ax.hist(df[df["Exited"] == 0][selected_feature], bins=25, alpha=0.6, label="Retained", color="#0284c7", edgecolor="black")
            ax.hist(df[df["Exited"] == 1][selected_feature], bins=25, alpha=0.6, label="Churned", color="#ef4444", edgecolor="black")
            ax.tick_params(colors='#0f172a')
            ax.spines['bottom'].set_color('#475569')
            ax.spines['left'].set_color('#475569')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_title(f"{selected_feature} Distribution Analysis", color='#0f172a', fontsize=12)
            ax.legend(facecolor="#ffffff", edgecolor="#cbd5e1")
            st.pyplot(fig)
        else:
            fig, ax = plt.subplots(figsize=(8, 4), facecolor="#f0f5fa")
            ax.set_facecolor("#ffffff")
            pd.crosstab(df[selected_feature], df["Exited"]).plot(kind="bar", stacked=True, color=["#0284c7", "#ef4444"], ax=ax)
            ax.tick_params(colors='#0f172a')
            ax.spines['bottom'].set_color('#475569')
            ax.spines['left'].set_color('#475569')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_title(f"{selected_feature} Segments", color='#0f172a', fontsize=12)
            ax.set_ylabel("Customer Count", color='#0f172a')
            ax.set_xlabel(selected_feature, color='#0f172a')
            ax.legend(["Retained", "Churned"], facecolor="#ffffff", edgecolor="#cbd5e1")
            st.pyplot(fig)

# ========================================
# TAB 3: DECISION METRICS (DIAGNOSTICS)
# ========================================
with tab_diagnostics:
    st.subheader("Model Diagnostic Statistics")
    
    # Process test split on-the-fly for real-time validation score
    eval_df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)
    eval_df = pd.get_dummies(eval_df, columns=["Geography", "Gender"], drop_first=True)
    
    for col in eval_df.columns:
        if eval_df[col].dtype == "bool":
            eval_df[col] = eval_df[col].astype(int)

    X = eval_df.drop("Exited", axis=1)
    y = eval_df["Exited"]
    
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_test_scaled = scaler.transform(X_test)
    pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Validation Accuracy", f"{acc * 100:.2f}%")
    col2.metric("Precision Index", f"{prec:.3f}")
    col3.metric("Recall Sensitivity", f"{rec:.3f}")
    col4.metric("F1 Optimization Score", f"{f1:.3f}")

    st.markdown("---")
    
    col_cm, col_imp = st.columns([1, 1])
    
    with col_cm:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(facecolor="#f0f5fa")
        cm = confusion_matrix(y_test, pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained", "Exited"])
        disp.plot(ax=ax, cmap=plt.cm.Blues)
        ax.tick_params(colors='#0f172a')
        st.pyplot(fig)
        
    with col_imp:
        st.subheader("Relative Feature Importance")
        importance_vals = model.feature_importances_
        feature_names = X.columns
        importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importance_vals})
        importance_df = importance_df.sort_values(by="Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(6, 5.2), facecolor="#f0f5fa")
        ax.set_facecolor("#ffffff")
        ax.barh(importance_df["Feature"], importance_df["Importance"], color="#0284c7")
        ax.tick_params(colors='#0f172a')
        ax.spines['bottom'].set_color('#475569')
        ax.spines['left'].set_color('#475569')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        st.pyplot(fig)

# ========================================
# TAB 4: RISK EVALUATOR (CALCULATOR)
# ========================================
with tab_calculator:
    st.subheader("Evaluate Client Retention Profile")
    st.write("Provide the demographics, financial background, and status details for a client below to calculate churn risk.")
    st.markdown("<br>", unsafe_allow_html=True)

    # Clean grouped cards structure
    col_dem, col_fin, col_rel = st.columns(3)

    with col_dem:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color: #0f172a !important;'>👤 Client Demographics</h3>", unsafe_allow_html=True)
        age = st.slider("Age (Years)", 18, 90, 38)
        gender = st.selectbox("Client Gender", ["Female", "Male"])
        geography = st.selectbox("Registered Location", ["France", "Germany", "Spain"])
        st.markdown('</div>', unsafe_allow_html=True)

    with col_fin:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color: #0f172a !important;'>💳 Financial Standing</h3>", unsafe_allow_html=True)
        credit_score = st.slider("Credit Score", 300, 850, 640)
        balance = st.number_input("Current Account Balance ($)", min_value=0.0, value=65000.0, step=2500.0)
        salary = st.number_input("Estimated Annual Salary ($)", min_value=0.0, value=110000.0, step=5000.0)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_rel:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color: #0f172a !important;'>🤝 Bank Relationship</h3>", unsafe_allow_html=True)
        tenure = st.slider("Account Age / Tenure (Years)", 0, 10, 4)
        num_products = st.slider("Number of Active Products", 1, 4, 2)
        has_card = st.selectbox("Possesses Bank Credit Card?", ["No", "Yes"])
        is_active = st.selectbox("Registered as Active Member?", ["No", "Yes"])
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Process inputs on click
    if st.button("RUN RETENTION RISK EVALUATION", use_container_width=True):
        has_card_val = 1 if has_card == "Yes" else 0
        is_active_val = 1 if is_active == "Yes" else 0
        gender_male = 1 if gender == "Male" else 0
        
        geography_germany = 0
        geography_spain = 0
        if geography == "Germany":
            geography_germany = 1
        elif geography == "Spain":
            geography_spain = 1

        # Aligns layout directly with expected model feature schema
        raw_row = np.array([[
            credit_score, age, tenure, balance, num_products, 
            has_card_val, is_active_val, salary, 
            geography_germany, geography_spain, gender_male
        ]])

        scaled_row = scaler.transform(raw_row)
        prediction = model.predict(scaled_row)[0]
        prob = model.predict_proba(scaled_row)[0]

        attrition_probability = prob[1] * 100

        # UI results presentation
        if prediction == 1:
            color_theme = "linear-gradient(90deg, #991b1b, #ef4444)"
            status_tag = "CRITICAL CHURN RISK WARNING"
        else:
            color_theme = "linear-gradient(90deg, #10b981, #059669)"
            status_tag = "SECURE (LOW RISK OF CHURN)"

        st.markdown(f"""
        <div style="
            background: {color_theme};
            padding: 30px;
            border-radius: 12px;
            text-align: center;
            font-size: 26px;
            font-weight: 700;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
            color: white;">
            Risk Evaluation: {status_tag}<br>
            Calculated Probability of Churn: {attrition_probability:.2f}%
        </div>
        """, unsafe_allow_html=True)
        
        st.balloons()