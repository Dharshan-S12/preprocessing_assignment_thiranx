import streamlit as st
import pandas as pd
import plotly.express as px
import os

# Set page config
dark_bg = "#0F1117"
card_bg = "#1E2130"
accent = "#7C83FD"
text_color = "#E8EAF0"
st.set_page_config(
    page_title="Titanic Survival Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🚢"
)

# Custom CSS for dark theme
st.markdown(f"""
    <style>
        .stApp {{ background-color: {dark_bg}; color: {text_color}; }}
        .css-1d391kg, .css-1v0mbdj {{ background-color: {card_bg} !important; }}
        .css-1cpxqw2, .css-ffhzg2 {{ color: {text_color} !important; }}
        .css-1aumxhk {{ color: {accent} !important; }}
    </style>
""", unsafe_allow_html=True)

# Load cleaned data
data_path = os.path.join(os.path.dirname(__file__), '..', 'titanic_cleaned.csv')
df = pd.read_csv(data_path)

# Sidebar filters
st.sidebar.header("Filter Passengers")
gender = st.sidebar.multiselect("Gender", options=df["sex"].unique(), default=list(df["sex"].unique()))
pclass = st.sidebar.multiselect("Class", options=sorted(df["pclass"].unique()), default=sorted(df["pclass"].unique()))
age_min, age_max = int(df["age"].min()), int(df["age"].max())
age_range = st.sidebar.slider("Age Range", min_value=age_min, max_value=age_max, value=(age_min, age_max))
embarked = st.sidebar.multiselect("Embarked Port", options=df["embarked"].unique(), default=list(df["embarked"].unique()))

# Filter data
df_filt = df[
    (df["sex"].isin(gender)) &
    (df["pclass"].isin(pclass)) &
    (df["age"].between(*age_range)) &
    (df["embarked"].isin(embarked))
]

# Main dashboard
total = len(df_filt)
survived = df_filt["survived"].sum()
survival_rate = survived / total * 100 if total > 0 else 0

st.title("🚢 Titanic Survival Dashboard")
st.markdown(f"**Filtered Passengers:** {total}  |  **Survivors:** {survived}  |  **Survival Rate:** {survival_rate:.1f}%")

col1, col2, col3 = st.columns(3)
col1.metric("Total Passengers", total)
col2.metric("Survivors", survived)
col3.metric("Survival Rate (%)", f"{survival_rate:.1f}")

# Survival by gender/class
col4, col5 = st.columns(2)
with col4:
    st.subheader("Survival Rate by Gender")
    fig1 = px.bar(df_filt.groupby("sex")["survived"].mean().reset_index(), x="sex", y="survived", color="sex",
                  labels={"survived": "Survival Rate", "sex": "Gender"}, color_discrete_sequence=[accent, accent])
    st.plotly_chart(fig1, use_container_width=True)
with col5:
    st.subheader("Survival Rate by Class")
    fig2 = px.bar(df_filt.groupby("pclass")["survived"].mean().reset_index(), x="pclass", y="survived", color="pclass",
                  labels={"survived": "Survival Rate", "pclass": "Class"}, color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig2, use_container_width=True)

# Age distribution
st.subheader("Age Distribution by Survival")
fig3 = px.histogram(df_filt, x="age", color="survived", nbins=30, barmode="overlay",
                    labels={"survived": "Survived", "age": "Age"}, color_discrete_map={0: card_bg, 1: accent})
st.plotly_chart(fig3, use_container_width=True)

# Fare vs Age scatter
st.subheader("Fare vs Age (Colored by Survival)")
fig4 = px.scatter(df_filt, x="age", y="fare", color="survived", symbol="sex",
                  labels={"survived": "Survived", "age": "Age", "fare": "Fare"},
                  color_discrete_map={0: card_bg, 1: accent})
st.plotly_chart(fig4, use_container_width=True)

# Show summary report
def show_report():
    report_path = os.path.join(os.path.dirname(__file__), '..', 'summary_report.txt')
    if os.path.exists(report_path):
        with open(report_path, encoding="utf-8") as f:
            st.markdown("---")
            st.subheader("📋 Summary Report")
            st.text(f.read())
    else:
        st.info("Summary report not found.")

show_report()