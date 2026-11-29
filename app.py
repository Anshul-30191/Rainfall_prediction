import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Rainfall Prediction",
    page_icon="🌧️",
    layout="wide"
)

# ---------------- DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background-color: #0e1525;
    color: white;
}
h1, h2, h3 {
    color: #e8f1ff;
}
div[data-testid="stMetric"] {
    background: #19243a;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #293b58;
}
.stButton>button {
    width: 100%;
    height: 55px;
    border-radius: 12px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.title("🌧️ Rainfall Prediction System")
st.caption("Machine Learning Based Weather Prediction")

st.markdown("""
This application predicts the possibility of rainfall using
weather parameters and a trained Machine Learning model.
""")

st.divider()

# ---------------- MODEL LOAD ----------------
@st.cache_resource
def load_model():
    with open("rainfall_model.pkl", "rb") as f:
        model = pickle.load(f)

    # Handle dictionary-based model files
    if isinstance(model, dict):
        if "lr_model" in model:
            model = model["lr_model"]
        elif "logistic_model" in model:
            model = model["logistic_model"]
        elif "model" in model:
            model = model["model"]

    return model

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error("Model could not be loaded.")
    st.code(str(e))

# ---------------- SIDEBAR ----------------
st.sidebar.title("🌦️ Weather Parameters")
st.sidebar.write("Enter weather conditions below.")

day = st.sidebar.slider("Day of Year", 1, 366, 180)

pressure = st.sidebar.slider(
    "Pressure (hPa)", 980.0, 1040.0, 1010.0
)

maxtemp = st.sidebar.slider(
    "Maximum Temperature (°C)", 10.0, 45.0, 30.0
)

temperature = st.sidebar.slider(
    "Temperature (°C)", 5.0, 40.0, 25.0
)

mintemp = st.sidebar.slider(
    "Minimum Temperature (°C)", 0.0, 35.0, 20.0
)

dewpoint = st.sidebar.slider(
    "Dew Point (°C)", 0.0, 30.0, 18.0
)

humidity = st.sidebar.slider(
    "Humidity (%)", 0.0, 100.0, 60.0
)

cloud = st.sidebar.slider(
    "Cloud Cover (%)", 0.0, 100.0, 50.0
)

sunshine = st.sidebar.slider(
    "Sunshine (Hours)", 0.0, 15.0, 6.0
)

winddirection = st.sidebar.slider(
    "Wind Direction (°)", 0.0, 360.0, 180.0
)

windspeed = st.sidebar.slider(
    "Wind Speed", 0.0, 100.0, 10.0
)

# ---------------- FEATURES ----------------
feature_names = [
    "day",
    "pressure",
    "maxtemp",
    "temperature",
    "mintemp",
    "dewpoint",
    "humidity",
    "cloud",
    "sunshine",
    "winddirection",
    "windspeed"
]

input_data = pd.DataFrame([[
    day,
    pressure,
    maxtemp,
    temperature,
    mintemp,
    dewpoint,
    humidity,
    cloud,
    sunshine,
    winddirection,
    windspeed
]], columns=feature_names)

# ---------------- PREDICTION ----------------
st.subheader("🔮 Rainfall Prediction")

if st.button("Predict Rainfall 🌧️", type="primary"):

    if model_loaded:

        try:
            prediction = model.predict(input_data)[0]

            # Get probability from trained model
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_data)[0]

                classes = list(model.classes_)

                rain_probability = 0
                no_rain_probability = 0

                for cls, prob in zip(classes, probabilities):
                    if str(cls).strip().lower() in ["1", "1.0", "yes", "rain", "true"]:
                        rain_probability = float(prob) * 100
                    else:
                        no_rain_probability = float(prob) * 100

            else:
                st.warning(
                    "The saved model does not support probability prediction."
                )
                rain_probability = None
                no_rain_probability = None

            # Prediction result
            is_rain = str(prediction).strip().lower() in [
                "1", "1.0", "yes", "rain", "true"
            ]

            st.divider()

            if is_rain:
                st.success("🌧️ Rainfall is Expected!")
            else:
                st.info("☀️ No Rainfall is Expected!")

            # Probability metrics
            if rain_probability is not None:

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "🌧️ Rainfall Probability",
                        f"{rain_probability:.2f}%"
                    )

                with col2:
                    st.metric(
                        "☀️ No Rainfall Probability",
                        f"{no_rain_probability:.2f}%"
                    )

                # Probability chart
                st.subheader("📊 Prediction Probability")

                probability_chart = pd.DataFrame({
                    "Probability (%)": [
                        rain_probability,
                        no_rain_probability
                    ]
                }, index=["Rainfall", "No Rainfall"])

                st.bar_chart(probability_chart)

                # Gauge-style progress
                st.write("Rainfall Chance")
                st.progress(
                    min(max(int(rain_probability), 0), 100)
                )

                if rain_probability >= 70:
                    st.warning("High chance of rainfall.")
                elif rain_probability >= 40:
                    st.info("Moderate chance of rainfall.")
                else:
                    st.success("Low chance of rainfall.")

        except Exception as e:
            st.error("Prediction error occurred.")
            st.code(str(e))

# ---------------- MODEL PERFORMANCE ----------------
st.divider()
st.subheader("📈 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Logistic Regression Accuracy", "83.78%")

with col2:
    st.metric("Random Forest Accuracy", "78.38%")

st.write("### Model Accuracy Comparison")

accuracy_df = pd.DataFrame({
    "Accuracy (%)": [83.78, 78.38]
}, index=["Logistic Regression", "Random Forest"])

st.bar_chart(accuracy_df)

# ---------------- CONFUSION MATRIX ----------------
st.subheader("📊 Confusion Matrix")

confusion_matrix = pd.DataFrame(
    [[16, 8], [4, 46]],
    index=["Actual No Rain", "Actual Rain"],
    columns=["Predicted No Rain", "Predicted Rain"]
)

st.dataframe(confusion_matrix, use_container_width=True)

st.caption(
    "Logistic Regression evaluation on the test dataset."
)

# ---------------- DATASET ----------------
st.divider()
st.subheader("📁 Dataset Analysis")

if os.path.exists("Rainfall.csv"):

    try:
        df = pd.read_csv("Rainfall.csv")

        st.write("### Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Records", len(df))

        with col2:
            st.metric("Total Features", len(df.columns))

        with col3:
            st.metric("Missing Values", int(df.isnull().sum().sum()))

        st.write("### Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        st.write("### Dataset Statistics")
        st.dataframe(df.describe(), use_container_width=True)

        if "rainfall" in df.columns:

            st.write("### Rainfall Distribution")

            rainfall_counts = df["rainfall"].value_counts()

            st.bar_chart(rainfall_counts)

        if "temperature" in df.columns:

            st.write("### Temperature Analysis")

            st.line_chart(df["temperature"])

        if "humidity" in df.columns:

            st.write("### Humidity Analysis")

            st.line_chart(df["humidity"])

        if "pressure" in df.columns:

            st.write("### Pressure Analysis")

            st.line_chart(df["pressure"])

    except Exception as e:
        st.warning("Dataset analysis could not be loaded.")
        st.code(str(e))

else:
    st.info(
        "Rainfall.csv is not present in the repository. "
        "Dataset charts will appear after adding the CSV file."
    )

# ---------------- FOOTER ----------------
st.divider()

st.markdown("""
### 👨‍🎓 Project Details

*Project:* Rainfall Prediction Using Machine Learning

*Student:* Anshul Saini

*Roll Number:* 24012900030

*Institute:* Shobhit University, Gangoh, Saharanpur

*Academic Session:* 2026–2027

*Department:* Faculty of Computer Applications
""")

st.caption(
    "Academic project for educational purposes. "
    "Predictions depend on the trained model and input data."
)
