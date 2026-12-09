
import streamlit as st
import pandas as pd

from pathlib import Path
from datetime import datetime

from src.predict import predict_conditions


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
SAVE_FOLDER = PROJECT_ROOT / "saved_results"
SAVE_FOLDER.mkdir(parents=True, exist_ok=True)

SAVE_FILE = SAVE_FOLDER / "prediction_results.csv"


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HealthTrack AI",
    page_icon="🏥",
    layout="centered"
)


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🏥 HealthTrack AI")

st.subheader("AI-Powered Symptom Analysis")

st.write(
    "Enter your symptoms to explore potential health "
    "conditions suggested by our machine learning model."
)

st.info(
    "This application uses a small synthetic dataset "
    "for educational and demonstration purposes."
)

st.divider()


# --------------------------------------------------
# SYMPTOM INPUT FORM
# --------------------------------------------------

st.header("Enter Your Symptoms")

with st.form("symptom_form"):

    symptoms = st.text_area(
        "Describe your symptoms",
        placeholder=(
            "Example: fever, headache, body aches, fatigue"
        ),
        height=120
    )

    predict_button = st.form_submit_button(
        "Predict Conditions",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION PROCESSING
# --------------------------------------------------

if predict_button:

    if not symptoms or not symptoms.strip():

        st.error("Please enter at least one symptom")

        st.session_state.pop("prediction_results", None)
        st.session_state.pop("submitted_symptoms", None)

    else:

        try:

            with st.spinner("Analyzing your symptoms..."):

                results = predict_conditions(
                    symptoms.strip(),
                    top_n=3
                )

            st.session_state["prediction_results"] = results
            st.session_state["submitted_symptoms"] = symptoms.strip()

        except Exception:

            st.session_state.pop("prediction_results", None)
            st.session_state.pop("submitted_symptoms", None)

            st.error(
                "Unable to predict conditions at this time"
            )


# --------------------------------------------------
# DISPLAY PREDICTION RESULTS
# --------------------------------------------------

if "prediction_results" in st.session_state:

    results = st.session_state["prediction_results"]
    submitted_symptoms = st.session_state["submitted_symptoms"]

    st.divider()

    st.header("Prediction Results")

    st.write("**Your symptoms:**", submitted_symptoms)

    st.caption(
        "The following are model suggestions, not medical diagnoses."
    )

    # Display individual predictions
    for index, result in enumerate(results, start=1):

        st.markdown(f"### {index}. {result['condition']}")

        st.metric(
            label="Model Score",
            value=f"{result['score']:.2f}%"
        )

    # Results chart
    st.subheader("Model Score Comparison")

    results_df = pd.DataFrame(results)

    chart_df = results_df.set_index("condition")[["score"]]

    st.bar_chart(chart_df)

    st.caption(
        "Model scores are outputs from the classifier. "
        "They are not calibrated medical probabilities."
    )

    st.divider()

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    st.subheader("Save Prediction Results")

    st.write(
        "You can save these results as a CSV file "
        "inside the project's saved_results folder."
    )

    if st.button("Save Results", use_container_width=True):

        try:

            timestamp = datetime.now().isoformat(
                timespec="seconds"
            )

            rows = []

            for result in results:

                rows.append({
                    "timestamp": timestamp,
                    "symptoms": submitted_symptoms,
                    "condition": result["condition"],
                    "model_score": result["score"]
                })

            new_df = pd.DataFrame(rows)

            if SAVE_FILE.exists():

                new_df.to_csv(
                    SAVE_FILE,
                    mode="a",
                    header=False,
                    index=False
                )

            else:

                new_df.to_csv(
                    SAVE_FILE,
                    index=False
                )

            st.success("Prediction results saved successfully!")

        except Exception:

            st.error("Unable to save results at this time")


# --------------------------------------------------
# MEDICAL DISCLAIMER
# --------------------------------------------------

st.divider()

st.warning(
    """
    **Medical Disclaimer**

    HealthTrack AI is an educational demonstration using
    a small synthetic dataset. Its predictions are not
    medically validated and must not be used for diagnosis,
    treatment decisions, or emergencies.

    Please consult a qualified healthcare professional
    for medical advice.
    """
)

st.caption("HealthTrack AI | Machine Learning Project")
