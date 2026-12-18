
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Bank Marketing Form",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Bank Marketing Customer Form")
st.write("Enter customer information and validate the input.")

# Load cleaned dataset to get the correct schema and categories
@st.cache_data
def load_data():
    return pd.read_csv("bank_marketing_cleaned.csv")

df = load_data()

target = "y"
excluded_features = ["duration", "campaign"]

feature_columns = [
    col for col in df.columns
    if col not in [target] + excluded_features + ["age_group"]
]

numeric_columns = df[feature_columns].select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = [
    col for col in feature_columns
    if col not in numeric_columns
]

st.subheader("Customer Information")

customer_input = {}

with st.form("customer_form"):

    for col in numeric_columns:

        min_value = float(df[col].min())
        max_value = float(df[col].max())
        default_value = float(df[col].median())

        customer_input[col] = st.number_input(
            col.replace("_", " ").title(),
            min_value=min_value,
            max_value=max_value,
            value=default_value
        )

    for col in categorical_columns:

        options = sorted(df[col].dropna().unique().tolist())

        customer_input[col] = st.selectbox(
            col.replace("_", " ").title(),
            options=options
        )

    submitted = st.form_submit_button("Validate Customer Data")

if submitted:

    input_df = pd.DataFrame([customer_input])

    # Ensure the same feature order as the training data
    input_df = input_df[feature_columns]

    errors = []

    # Basic validation
    if input_df["age"].iloc[0] <= 0:
        errors.append("Age must be greater than zero.")

    if input_df["day"].iloc[0] < 1 or input_df["day"].iloc[0] > 31:
        errors.append("Day must be between 1 and 31.")

    if input_df["pdays"].iloc[0] < 0:
        errors.append("pdays cannot be negative.")

    if input_df["previous"].iloc[0] < 0:
        errors.append("Previous contacts cannot be negative.")

    if errors:
        for error in errors:
            st.error(error)
    else:
        st.success("Input data is valid!")

        st.subheader("Validated Customer Data")
        st.dataframe(input_df)

        st.write("Input schema matches the selected model features.")
