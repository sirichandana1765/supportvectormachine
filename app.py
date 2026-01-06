import streamlit as st
import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
import requests
from datetime import datetime
from sklearn.svm import SVC  # Support Vector Classifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix

# logger
def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")

# session state initialization
if "cleaned_saved" not in st.session_state:
    st.session_state.cleaned_saved = False

# folder setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "cleaned")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)
log("application started")
log(f"raw data directory: {RAW_DIR}")
log(f"cleaned data directory: {CLEAN_DIR}")

# page configuration
st.set_page_config("END TO END SVM", layout="wide")
st.title("End to End SVM Platform")

# sidebar: settings
st.sidebar.header(" SVM Settings")
kernel = st.sidebar.selectbox("Kernel", ["linear", "poly", "rbf", "sigmoid"])
C = st.sidebar.slider("C (Regularization)", 0.01, 10.0, 1.0)
gamma = st.sidebar.selectbox("Gamma", ["scale", "auto"])
log(f"SVM settings ----> kernel: {kernel}, C: {C}, gamma: {gamma}")

# step 1: Data Ingestion
st.header("Step 1: Data Ingestion ")
log("step 1: data ingestion started")
option = st.radio("choose data source", ("Upload CSV", "Download Dataset"))
df = None
if option == "Download Dataset":
    if st.button("Download Iris Dataset"):
        log("Iris dataset downloaded")
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
        response = requests.get(url)
        raw_path = os.path.join(RAW_DIR, "iris.csv")
        with open(raw_path, "wb") as f:
            f.write(response.content)
        df = pd.read_csv(raw_path)
        st.success("Iris dataset downloaded successfully")
        log(f"Iris data saved at {raw_path}")
if option == "Upload CSV":
    uploaded_file = st.file_uploader("Upload  CSV ", type=["csv"])
    if uploaded_file is not None:
        raw_path = os.path.join(RAW_DIR, uploaded_file.name)
        with open(raw_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        df = pd.read_csv(raw_path)
        st.success("File uploaded successfully")
        log(f"Uploaded data saved at {raw_path}")

# step 2: EDA
if df is not None:
    st.header("Step 2: Exploratory Data Analysis (EDA)")
    log("step 2: EDA started")
    st.dataframe(df.head())
    st.write("shape", df.shape)
    st.write("Missing", df.isnull().sum())
    fig, ax = plt.subplots()
    sns.heatmap(df.corr(numeric_only=True, annot=True, ax=ax, cmap="coolwarm"))
    st.pyplot(fig)
    log("EDA completed")

# step 3: Data cleaning
if df is not None:
    st.header("Step 3: Data Cleaning")
    log("step 3: data cleaning started")
    strategy = st.selectbox("Missing values strategy", ["mean", "median", "Drop Rows"])
    df_clean = df.copy()
    if strategy == "Drop Rows":
        df_clean = df_clean.dropna()
    else:
        for col in df_clean.select_dtypes(include=np.number):
            if strategy == "mean":
                df_clean[col] = (df_clean[col].fillna(df_clean[col].mean()))
            else:
                df_clean[col] = (df_clean[col].fillna(df_clean[col].median()))
    st.session_state.df_clean = df_clean
    st.success("Data cleaning completed")
else:
    st.info("please complete step 1 (Data Ingestion) first...")

# step 4: Save cleaned data
if st.button("Save cleaned Dataset"):
    if st.session_state.df_clean is None:
        st.error("No cleaned data found. Please complete step 3 first.....")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        clean_filename = f"cleaned_dataset_{timestamp}.csv"
        clean_path = os.path.join(CLEAN_DIR, clean_filename)
        st.session_state.df_clean.to_csv(clean_path, index=False)
        st.success("Cleaned data saved successfully")
        st.info(f"Saved at {clean_path}")
        log(f"Cleaned data saved at {clean_path}")

# step 5: Load cleaned Dataset
st.header("Step 5: Load cleaned Dataset")
clean_files = os.listdir(CLEAN_DIR)
if not clean_files:
    st.warning("No cleaned files found. Please complete step 4 first....")
    log("No cleaned datasets available")
else:
    selected = st.selectbox("Select cleaned dataset", clean_files)
    df_model = pd.read_csv(os.path.join(CLEAN_DIR, selected))
    st.success(f"Loaded dataset: {selected}")
    log(f"Loaded cleaned dataset {selected}")
    st.dataframe(df_model.head())

# step 6: Train SVM
st.header("Step 6: Train SVM")
log("step 6 started: SVM training")
target = st.selectbox("Select target column", df_model.columns)
y = df_model[target]

# If target is categorical, encode it
if y.dtype == "object":
    y = LabelEncoder().fit_transform(y)
    log("Target column encoded")

# Select numeric features only
x = df_model.drop(columns=[target])
x = x.select_dtypes(include=[np.number])

if x.empty:
    st.error("No numeric features available for modeling...")
    st.stop()

# Scale features
scaler = StandardScaler()
x = scaler.fit_transform(x)

# Train-Test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)

# Train SVM model
model = SVC(kernel=kernel, C=C, gamma=gamma)
model.fit(x_train, y_train)

# Evaluate model
y_pred = model.predict(x_test)
acc = accuracy_score(y_test, y_pred)
st.success(f"Accuracy: {acc:.2f}")
log(f"SVM trained successfully | Accuracy: {acc:.2f}")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(3, 3), dpi=100)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)

plt.tight_layout()
st.pyplot(fig)





