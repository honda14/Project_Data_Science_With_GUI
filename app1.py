# =====================================
# Cafe Sales Prediction Project (GUI)
# Streamlit App: EDA + Cleaning + Linear Regression + Prediction
# =====================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression

# -------------------------------------
# Page Config
# -------------------------------------
st.set_page_config(page_title="Cafe Sales Prediction", layout="wide")
st.title("Cafe Sales Prediction Project")
st.write("EDA + Cleaning + Linear Regression (ONLY) + Manual Prediction (GUI)")

# -------------------------------------
# Helpers
# -------------------------------------
BAD_TOKENS = ["unknown", "error", "err", "?", "-", "--", "null", "none", "na", "n/a", "", " ", "nan"]

def probabilistic_impute(series: pd.Series, seed=42):
    """Fill NaNs by sampling from existing distribution (keeps proportions)."""
    rng = np.random.default_rng(seed)
    s = series.copy()
    missing = s.isna()
    if missing.sum() == 0:
        return s
    dist = s.loc[~missing].value_counts(normalize=True)
    if dist.empty:
        return s.fillna("unknown")
    fill_vals = rng.choice(dist.index.to_numpy(), size=int(missing.sum()), p=dist.values)
    s.loc[missing] = fill_vals
    return s

def apply_iqr_to_nan(df_: pd.DataFrame, col: str):
    Q1 = df_[col].quantile(0.25)
    Q3 = df_[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = (df_[col] < lower) | (df_[col] > upper)
    out_n = int(outliers.sum())
    df_.loc[outliers, col] = np.nan
    return out_n, lower, upper

def clean_cafe_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()

    # 1) normalize text
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.lower().str.strip()

    # 2) replace bad tokens
    df.replace(BAD_TOKENS, np.nan, inplace=True)

    # 3) Transaction ID: drop missing + duplicates
    if "Transaction ID" in df.columns:
        df.dropna(subset=["Transaction ID"], inplace=True)
        df.drop_duplicates(subset=["Transaction ID"], keep="first", inplace=True)

    # 4) Item
    if "Item" in df.columns:
        df.loc[df["Item"].isna() | (df["Item"].astype(str).str.strip() == ""), "Item"] = np.nan
        df["Item"] = df["Item"].fillna("unknown_item")

    # 5) numeric convert
    for c in ["Quantity", "Price_Per_Unit", "TotalSpent"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # 6) Date parse + impute mode
    if "Transaction Date" in df.columns:
        df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")
        if df["Transaction Date"].isna().any():
            md = df["Transaction Date"].mode()
            if len(md) > 0:
                df["Transaction Date"] = df["Transaction Date"].fillna(md[0])

    # 7) IQR: Quantity, Price_Per_Unit -> NaN
    for c in ["Quantity", "Price_Per_Unit"]:
        if c in df.columns:
            apply_iqr_to_nan(df, c)

    # 8) impute Quantity/Price (median) + TotalSpent smart
    if "Quantity" in df.columns:
        df.loc[df["Quantity"] <= 0, "Quantity"] = np.nan
        df["Quantity"] = df["Quantity"].fillna(df["Quantity"].median())

    if "Price_Per_Unit" in df.columns:
        df.loc[df["Price_Per_Unit"] <= 0, "Price_Per_Unit"] = np.nan
        df["Price_Per_Unit"] = df["Price_Per_Unit"].fillna(df["Price_Per_Unit"].median())

    if {"Quantity", "Price_Per_Unit", "TotalSpent"}.issubset(df.columns):
        df.loc[df["TotalSpent"] <= 0, "TotalSpent"] = np.nan
        mask = df["TotalSpent"].isna() & df["Quantity"].notna() & df["Price_Per_Unit"].notna()
        df.loc[mask, "TotalSpent"] = df.loc[mask, "Quantity"] * df.loc[mask, "Price_Per_Unit"]
        df["TotalSpent"] = df["TotalSpent"].fillna(df["TotalSpent"].median())

    # 9) Payment Method, Location (probabilistic)
    if "Payment Method" in df.columns:
        df.loc[df["Payment Method"].astype(str).str.strip() == "", "Payment Method"] = np.nan
        df["Payment Method"] = probabilistic_impute(df["Payment Method"], seed=42)

    if "Location" in df.columns:
        df.loc[df["Location"].astype(str).str.strip() == "", "Location"] = np.nan
        df["Location"] = probabilistic_impute(df["Location"], seed=7)

    # 10) drop full duplicates
    df.drop_duplicates(inplace=True)

    return df

@st.cache_data(show_spinner=False)
def load_csv_from_path(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

@st.cache_data(show_spinner=False)
def load_csv_from_upload(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)

# -------------------------------------
# Sidebar - Data Source
# -------------------------------------
path="dirty_file.csv"
st.sidebar.header("Data Source")
source = st.sidebar.radio("Choose input", ["Load from file path", "Upload CSV"])

df_raw = None
if source == "Load from file path":
    path = st.sidebar.text_input("CSV path", value="dirty_file.csv")
    if st.sidebar.button("Load Dataset"):
        try:
            df_raw = load_csv_from_path(path)
            st.sidebar.success("Loaded ✅")
        except Exception as e:
            st.sidebar.error(f"Failed: {e}")
else:
    up = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        try:
            df_raw = load_csv_from_upload(up)
            st.sidebar.success("Uploaded ✅")
        except Exception as e:
            st.sidebar.error(f"Failed: {e}")

if df_raw is None:
    st.warning("Load or upload a CSV to start.")
    st.stop()

# -------------------------------------
# Raw Preview
# -------------------------------------
st.header("1) Raw Data Preview")
colA, colB = st.columns([2, 1])
with colA:
    st.dataframe(df_raw.head(20))
with colB:
    st.write("Shape:", df_raw.shape)
    st.write("Columns:", list(df_raw.columns))
    st.write("Missing values:")
    st.write(df_raw.isna().sum())

# -------------------------------------
# Cleaning
# -------------------------------------
st.header("2) Cleaning")
do_clean = st.checkbox("Apply Cleaning Pipeline", value=True)

if do_clean:
    with st.spinner("Cleaning..."):
        df = clean_cafe_data(df_raw)
    st.success("Cleaning done ✅")
else:
    df = df_raw.copy()

st.write("Shape after step:", df.shape)
st.write("Missing after step:")
st.write(df.isna().sum())

st.download_button(
    "Download Clean CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="clean_file.csv",
    mime="text/csv"
)

# -------------------------------------
# EDA + Visualization
# -------------------------------------
st.header("3) EDA + Visualization")

left, right = st.columns(2)

with left:
    if "Item" in df.columns:
        st.subheader("Top Selling Items (Exclude unknown_item)")
        fig, ax = plt.subplots()
        temp = df[df["Item"] != "unknown_item"]["Item"].value_counts().head(10)
        temp.plot(kind="bar", ax=ax)
        ax.set_xlabel("Item")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    if "Payment Method" in df.columns:
        st.subheader("Payment Method Distribution")
        fig, ax = plt.subplots()
        df["Payment Method"].value_counts().plot(kind="bar", ax=ax)
        ax.set_xlabel("Payment Method")
        ax.set_ylabel("Count")
        st.pyplot(fig)

with right:
    if "Location" in df.columns:
        st.subheader("Location Distribution")
        fig, ax = plt.subplots()
        df["Location"].value_counts().plot(kind="bar", ax=ax)
        ax.set_xlabel("Location")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    if {"Quantity", "TotalSpent"}.issubset(df.columns):
        st.subheader("Quantity vs TotalSpent")
        fig, ax = plt.subplots()
        ax.scatter(df["Quantity"], df["TotalSpent"])
        ax.set_xlabel("Quantity")
        ax.set_ylabel("TotalSpent")
        st.pyplot(fig)

st.subheader("Numeric Distributions + Correlation")
num_cols_eda = [c for c in ["Quantity", "Price_Per_Unit", "TotalSpent"] if c in df.columns]
if len(num_cols_eda) > 0:
    c1, c2, c3 = st.columns(3)
    for i, col in enumerate(num_cols_eda):
        fig, ax = plt.subplots()
        ax.hist(df[col].dropna(), bins=20)
        ax.set_title(f"{col} Distribution")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        [c1, c2, c3][i].pyplot(fig)

if set(["Quantity", "Price_Per_Unit", "TotalSpent"]).issubset(df.columns):
    fig, ax = plt.subplots()
    sns.heatmap(df[["Quantity", "Price_Per_Unit", "TotalSpent"]].corr(), annot=True, ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)

# -------------------------------------
# Model Training (Linear Regression ONLY)
# -------------------------------------
st.header("4) AI Module: TotalSpent Prediction (Linear Regression ONLY)")

required = {"TotalSpent", "Quantity", "Price_Per_Unit", "Payment Method", "Transaction Date"}
missing_cols = [c for c in required if c not in df.columns]
if missing_cols:
    st.error(f"Missing required columns: {missing_cols}")
    st.stop()

df_model = df.copy()
df_model["Transaction Date"] = pd.to_datetime(df_model["Transaction Date"], errors="coerce")

# safety: fill any NaT with mode
if df_model["Transaction Date"].isna().any():
    md = df_model["Transaction Date"].mode()
    if len(md) > 0:
        df_model["Transaction Date"] = df_model["Transaction Date"].fillna(md[0])

# Feature Engineering
df_model["day"] = df_model["Transaction Date"].dt.day
df_model["month"] = df_model["Transaction Date"].dt.month
df_model["weekday"] = df_model["Transaction Date"].dt.weekday
df_model["QxP"] = df_model["Quantity"] * df_model["Price_Per_Unit"]

target = "TotalSpent"

# ✅ Important: we REMOVE high-noise categorical columns (Item, Location) from modeling
X = df_model.drop(columns=[target, "Transaction ID", "Transaction Date", "Item", "Location"], errors="ignore")
y = df_model[target]

num_features = [c for c in ["Quantity", "Price_Per_Unit", "QxP", "day", "month", "weekday"] if c in X.columns]
cat_features = [c for c in ["Payment Method"] if c in X.columns]

preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ],
    remainder="drop",
)

st.write("Numeric features:", num_features)
st.write("Categorical features:", cat_features)

test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
seed = st.number_input("Random seed", value=42, step=1)

pipe = Pipeline(steps=[("prep", preprocess), ("model", LinearRegression())])

if st.button("Train Model (Linear Regression)"):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=int(seed)
    )

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    st.success("Training done ✅")
    st.write("MAE :", round(mae, 4))
    st.write("RMSE:", round(rmse, 4))
    st.write("R2  :", round(r2, 4))
    st.write("Efficiency (%):", round(r2 * 100, 2))

    st.subheader("Actual vs Predicted")
    fig, ax = plt.subplots()
    ax.scatter(y_test, preds)
    ax.set_xlabel("Actual TotalSpent")
    ax.set_ylabel("Predicted TotalSpent")
    ax.set_title("Actual vs Predicted")
    st.pyplot(fig)

    # save to session
    st.session_state["trained_model"] = pipe
    st.session_state["df_model"] = df_model
    st.session_state["model_X_cols"] = X.columns.tolist()

# -------------------------------------
# Manual Prediction
# -------------------------------------
st.header("5) Manual Prediction")

if "trained_model" not in st.session_state:
    st.info("Train the model first to enable manual prediction.")
    st.stop()

trained_model = st.session_state["trained_model"]
dfm = st.session_state["df_model"]

col1, col2, col3 = st.columns(3)

with col1:
    q = st.number_input("Quantity", min_value=1.0, value=float(dfm["Quantity"].median()))
    p = st.number_input("Price_Per_Unit", min_value=0.1, value=float(dfm["Price_Per_Unit"].median()))

with col2:
    day = st.number_input("day (1..31)", 1, 31, int(dfm["day"].median()) if dfm["day"].notna().any() else 15)
    month = st.number_input("month (1..12)", 1, 12, int(dfm["month"].median()) if dfm["month"].notna().any() else 6)
    weekday = st.number_input("weekday (0=Mon..6=Sun)", 0, 6, int(dfm["weekday"].median()) if dfm["weekday"].notna().any() else 2)

with col3:
    pms = sorted(dfm["Payment Method"].dropna().unique().tolist())
    pm = st.selectbox("Payment Method", pms)

input_row = {
    "Quantity": q,
    "Price_Per_Unit": p,
    "QxP": q * p,
    "day": day,
    "month": month,
    "weekday": weekday,
    "Payment Method": pm,
}

if st.button("Predict TotalSpent"):
    input_df = pd.DataFrame([input_row])
    pred_val = trained_model.predict(input_df)[0]
    st.success(f"Predicted TotalSpent: {pred_val:.2f}")