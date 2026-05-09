import streamlit as st
import pandas as pd
import sqlite3
import joblib
import json
import plotly.express as px
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")

# ── load resources ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load('model/model.pkl')

@st.cache_data
def load_data():
    conn = sqlite3.connect('data/churn.db')
    df = pd.read_sql_query("SELECT * FROM customers", conn)
    conn.close()
    return df

@st.cache_data
def load_feature_cols():
    with open('data/feature_columns.json') as f:
        return json.load(f)

model = load_model()
df = load_data()
feature_cols = load_feature_cols()

# ── title ─────────────────────────────────────────────────────────────────────
st.title("Customer Churn Predictor")
st.caption("Telco dataset · 7,043 customers · SQL + scikit-learn pipeline")

tabs = st.tabs(["Overview", "Feature Importance", "Live Predictor"])
tab1, tab2, tab3 = tabs[0], tabs[1], tabs[2]

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    total = len(df)
    churned = (df['Churn Label'] == 'Yes').sum()
    churn_rate = round(churned / total * 100, 1)
    avg_tenure_churn = round(df[df['Churn Label'] == 'Yes']['Tenure Months'].mean(), 1)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{total:,}")
    col2.metric("Churned", f"{churned:,}")
    col3.metric("Churn Rate", f"{churn_rate}%")
    col4.metric("Avg Tenure (Churned)", f"{avg_tenure_churn} months")

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Churn Split")
        churn_counts = df['Churn Label'].value_counts().reset_index()
        churn_counts.columns = ['Churn', 'Count']
        fig = px.pie(churn_counts, names='Churn', values='Count',
                     color_discrete_sequence=['#2196F3', '#EF5350'])
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Churn by Contract Type")
        contract = df.groupby(['Contract', 'Churn Label']).size().reset_index(name='Count')
        fig = px.bar(contract, x='Contract', y='Count', color='Churn Label',
                     barmode='group', color_discrete_sequence=['#2196F3', '#EF5350'])
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Tenure Distribution by Churn")
        fig = px.histogram(df, x='Tenure Months', color='Churn Label',
                           barmode='overlay', opacity=0.7,
                           color_discrete_sequence=['#2196F3', '#EF5350'])
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Monthly Charges by Churn")
        fig = px.box(df, x='Churn Label', y='Monthly Charges', color='Churn Label',
                     color_discrete_sequence=['#2196F3', '#EF5350'])
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top 10 Reasons Customers Churned")
    reasons = (df[df['Churn Label'] == 'Yes']['Churn Reason']
               .value_counts().head(10).reset_index())
    reasons.columns = ['Reason', 'Count']
    fig = px.bar(reasons, x='Count', y='Reason', orientation='h',
                 color='Count', color_continuous_scale='Reds')
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Top 10 Features Driving Churn")
    st.caption("Based on Random Forest feature importances · AUC 0.851")

    feat_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False).head(10)

    fig = px.bar(feat_importance, x='Importance', y='Feature', orientation='h',
                 color='Importance', color_continuous_scale='Blues')
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Business Insights")
    st.markdown("""
    - **Total & Monthly Charges** are the strongest churn signals, customers paying more leave more
    - **Tenure** is the second biggest factor, customers past 3 years almost never leave
    - **Contract type** is critical, month to month customers churn at ~43% vs ~3% on two year contracts
    - **Tech Support** reduces churn, customers without it cite poor support as the #1 reason for leaving

    **Recommendation:** Bundle tech support into base plans, offer long term contract incentives 
    to month to month customers in their first 12 months, and flag high monthly charge customers 
    for proactive retention outreach.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — LIVE PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Enter Customer Details")
    st.caption("Get a real time churn probability prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

    with col2:
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    with col3:
        contract = st.selectbox("Contract", ["Month to month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 1000.0)

    st.divider()

    if st.button("Predict Churn Risk", use_container_width=True):
        input_dict = {
            'Gender': gender, 'Senior Citizen': senior,
            'Partner': partner, 'Dependents': dependents,
            'Tenure Months': tenure, 'Phone Service': phone_service,
            'Multiple Lines': multiple_lines, 'Internet Service': internet_service,
            'Online Security': online_security, 'Online Backup': online_backup,
            'Device Protection': device_protection, 'Tech Support': tech_support,
            'Streaming TV': streaming_tv, 'Streaming Movies': streaming_movies,
            'Contract': contract, 'Paperless Billing': paperless,
            'Payment Method': payment, 'Monthly Charges': monthly_charges,
            'Total Charges': total_charges
        }

        input_df = pd.DataFrame([input_dict])
        le = LabelEncoder()
        for col in input_df.select_dtypes(include='object').columns:
            input_df[col] = le.fit_transform(input_df[col])
        for col in feature_cols:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[feature_cols]

        prob = model.predict_proba(input_df)[0][1]
        risk_pct = round(prob * 100, 1)

        col1, col2 = st.columns([1, 2])
        with col1:
            if risk_pct >= 60:
                st.error(f"⚠️ High Churn Risk\n\n# {risk_pct}%")
            elif risk_pct >= 35:
                st.warning(f"⚡ Medium Churn Risk\n\n# {risk_pct}%")
            else:
                st.success(f"✅ Low Churn Risk\n\n# {risk_pct}%")

        with col2:
            st.markdown("**What this means:**")
            if risk_pct >= 60:
                st.markdown("This customer is at high risk of leaving. Consider a retention offer — a contract upgrade or tech support bundle could help.")
            elif risk_pct >= 35:
                st.markdown("This customer shows some risk signals. Monitor their usage and consider a proactive check in.")
            else:
                st.markdown("This customer looks stable. No immediate action needed.")