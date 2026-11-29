import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(
    page_title="Rainfall Prediction",
    page_icon="🌧️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}
div[data-testid="stMetric"] {
    background-color: #1c2940;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

FEATURES = [
    "day", "pressure", "maxtemp", "temperature",
    "mintemp", "dewpoint", "humidity", "cloud",
    "sunshine", "winddirection", "windspeed"
]

st.title("🌧️ Rainfall Prediction System")
st.write("Machine Learning Based Weather Prediction")
st.write(
    "Enter weather conditions to predict the possibility of rainfall."
)

# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_or_train_model():

    model = None
    model_source = ""

    # First try loading saved model with joblib
    if os.path.exists("rainfall_model.pkl"):
        try:
            model = joblib.load("rainfall_model.pkl")

            if isinstance(model, dict):
                for key in ["lr_model", "logistic_model", "model"]:
                    if key in model:
                        model = model[key]
                        break

            if hasattr(model, "predict"):
                model_source = "Saved Machine Learning Model"
            else:
                model = None

        except Exception:
            model = None

        # Fallback to pickle
        if model is None:
            try:
                with open("rainfall_model.pkl", "rb") as file:
                    model = pickle.load(file)

                if isinstance(model, dict):
                    for key in ["lr_model", "logistic_model", "model"]:
                        if key in model:
                            model = model[key]
                            break

                if not hasattr(model, "predict"):
                    model = None
                else:
                    model_source = "Saved Machine Learning Model"

            except Exception:
                model = None

    if model is not None:
        return model, model_source, None, None

    # If saved model cannot load, train from CSV
    if not os.path.exists("Rainfall.csv"):
        raise FileNotFoundError(
            "Neither a readable model nor Rainfall.csv was found."
        )

    df = pd.read_csv("Rainfall.csv")
    df.columns = df.columns.str.strip().str.lower()

    if "rainfall" not in df.columns:
        raise ValueError("Rainfall target column not found in CSV.")

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")

    y_raw = df["rainfall"].astype(str).str.strip().str.lower()

    mapping = {
        "yes": 1, "no": 0,
        "1": 1, "0": 0,
        "1.0": 1, "0.0": 0,
        "true": 1, "false": 0
    }

    y = y_raw.map(mapping)

    valid = y.notna() & X.notna().any(axis=1)
    X = X.loc[valid]
    y = y.loc[valid].astype(int)

    if y.nunique() != 2:
        raise ValueError("Dataset must contain both rainfall classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    trained_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    trained_model.fit(X_train, y_train)

    accuracy = accuracy_score(
        y_test, trained_model.predict(X_test)
    )

    matrix = confusion_matrix(
        y_test,
        trained_model.predict(X_test),
        labels=[0, 1]
    )

    return (
        trained_model,
        "Model trained from Rainfall.csv",
        accuracy,
        matrix
    )


try:
    model, model_source, trained_accuracy, trained_matrix = (
        load_or_train_model()
    )
    st.success("Machine Learning Model is ready!")
    st.caption("Model source: " + model_source)

except Exception as e:
    st.error("Model could not be loaded or trained.")
    st.code(str(e))
    st.stop()


# ---------------- INPUTS ----------------

st.sidebar.header("🌦️ Weather Parameters")

day = st.sidebar.slider("Day of Year", 1, 366, 180)
pressure = st.sidebar.slider("Pressure", 980.0, 1040.0, 1010.0)
maxtemp = st.sidebar.slider("Maximum Temperature", 10.0, 45.0, 30.0)
temperature = st.sidebar.slider("Temperature", 5.0, 40.0, 25.0)
mintemp = st.sidebar.slider("Minimum Temperature", 0.0, 35.0, 20.0)
dewpoint = st.sidebar.slider("Dew Point", 0.0, 30.0, 18.0)
humidity = st.sidebar.slider("Humidity (%)", 0.0, 100.0, 60.0)
cloud = st.sidebar.slider("Cloud Cover", 0.0, 100.0, 50.0)
sunshine = st.sidebar.slider("Sunshine (Hours)", 0.0, 15.0, 6.0)
winddirection = st.sidebar.slider("Wind Direction", 0.0, 360.0, 180.0)
windspeed = st.sidebar.slider("Wind Speed", 0.0, 100.0, 10.0)

input_data = pd.DataFrame([[
    day, pressure, maxtemp, temperature, mintemp,
    dewpoint, humidity, cloud, sunshine,
    winddirection, windspeed
]], columns=FEATURES)


# ---------------- PREDICTION ----------------

st.header("🔮 Rainfall Prediction")

if st.button("Predict Rainfall", type="primary"):

    try:
        prediction = model.predict(input_data)[0]

        if not hasattr(model, "predict_proba"):
            st.error("This model does not support probability prediction.")
            st.stop()

        probabilities = model.predict_proba(input_data)[0]
        classes = list(model.classes_)

        rain_probability = 0.0
        no_rain_probability = 0.0

        for cls, probability in zip(classes, probabilities):
            if str(cls).strip().lower() in ["1", "1.0", "yes", "true"]:
                rain_probability = float(probability) * 100
            else:
                no_rain_probability = float(probability) * 100

        is_rain = str(prediction).strip().lower() in [
            "1", "1.0", "yes", "true"
        ]

        st.divider()

        if is_rain:
            st.success("🌧️ Rainfall is Expected!")
        else:
            st.info("☀️ No Rainfall is Expected!")

        col1, col2 = st.columns(2)

        st.markdown(f"""
<div style="display:flex;gap:15px;flex-wrap:wrap;">
<div style="background:#19243a;padding:25px;border-radius:15px;flex:1;min-width:200px;">
<h3 style="color:white;">🌧️ Rainfall Probability</h3>
<h1 style="color:#36d399;">{rain_probability:.2f}%</h1>
</div>
<div style="background:#19243a;padding:25px;border-radius:15px;flex:1;min-width:200px;">
<h3 style="color:white;">☀️ No Rainfall Probability</h3>
<h1 style="color:#60a5fa;">{no_rain_probability:.2f}%</h1>
</div>
</div>
""", unsafe_allow_html=True)

        st.subheader("Probability Comparison")

        probability_df = pd.DataFrame({
            "Probability (%)": [
                rain_probability,
                no_rain_probability
            ]
        }, index=["Rainfall", "No Rainfall"])

        st.bar_chart(probability_df)

        st.write("Rainfall Chance")
        st.progress(int(round(rain_probability)))

        if rain_probability >= 70:
            st.warning("High chance of rainfall.")
        elif rain_probability >= 40:
            st.info("Moderate chance of rainfall.")
        else:
            st.success("Low chance of rainfall.")

    except Exception as e:
        st.error("Prediction failed.")
        st.code(str(e))


# ---------------- MODEL PERFORMANCE ----------------

st.divider()
st.header("📊 Model Performance")

if trained_accuracy is not None:
    st.metric(
        "Accuracy of Current Trained Model",
        f"{trained_accuracy * 100:.2f}%"
    )

    st.subheader("Confusion Matrix")
    st.dataframe(
        pd.DataFrame(
            trained_matrix,
            index=["Actual No Rain", "Actual Rain"],
            columns=["Predicted No Rain", "Predicted Rain"]
        ),
        use_container_width=True
    )

else:
    st.metric("Logistic Regression Accuracy", "83.78%")
    st.metric("Random Forest Accuracy", "78.38%")

    st.caption(
        "These are the previously recorded project evaluation results."
    )

    st.subheader("Previously Recorded Confusion Matrix")
    st.dataframe(
        pd.DataFrame(
            [[16, 8], [4, 46]],
            index=["Actual No Rain", "Actual Rain"],
            columns=["Predicted No Rain", "Predicted Rain"]
        ),
        use_container_width=True
    )


# ---------------- DATASET ANALYSIS ----------------

st.divider()
st.header("📁 Dataset Analysis")

if os.path.exists("Rainfall.csv"):

    try:
        df = pd.read_csv("Rainfall.csv")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Records", len(df))
        c2.metric("Total Columns", len(df.columns))
        c3.metric("Missing Values", int(df.isnull().sum().sum()))

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        st.subheader("Dataset Statistics")
        st.dataframe(df.describe(), use_container_width=True)

        if "rainfall" in df.columns:
            st.subheader("Rainfall Distribution")
            st.bar_chart(df["rainfall"].value_counts())

        for column in ["temperature", "humidity", "pressure"]:
            if column in df.columns:
                st.subheader(column.capitalize() + " Analysis")
                st.line_chart(
                    pd.to_numeric(df[column], errors="coerce")
                )

    except Exception as e:
        st.warning("Dataset analysis unavailable.")
        st.code(str(e))

else:
    st.info("Rainfall.csv is not available for dataset charts.")


# ---------------- PROJECT DETAILS ----------------

st.divider()
st.header("👨‍🎓 Project Details")

st.write("**Project:** Rainfall Prediction Using Machine Learning")
st.write("**Student:** Anshul Saini")
st.write("**Roll Number:** 24012900030")
st.write("**Institute:** Shobhit University, Gangoh, Saharanpur")
st.write("**Academic Session:** 2026–2027")
st.write("**Department:** Faculty of Computer Applications")

st.caption(
    "Academic project for educational purposes. "
    "This application is not an official weather forecast."
)
