"""MaRAI Streamlit app.

Run locally with:
    streamlit run app.py

The app only does inference; training and evaluation live in the ``marai``
package so the notebook, CLI and app cannot drift apart.
"""

from __future__ import annotations

import streamlit as st

from marai.config import INT_TO_LABEL
from marai.model import load_model, predict_one

st.set_page_config(
    page_title="MaRAI: Maternal Health Risk Demo",
    page_icon=None,
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


try:
    model = get_model()
except Exception as exc:  # noqa: BLE001 - surface a readable error in the UI
    st.error(
        "The model artifact could not be loaded. Run `python -m marai.train` "
        "to regenerate `models/marai_model.joblib`."
    )
    with st.expander("Error details"):
        st.exception(exc)
    st.stop()


st.title("MaRAI: Maternal Health Risk Demo")
st.write(
    "A research demo that estimates a maternal health risk category from six routine "
    "vitals using a random forest trained on synthetic data."
)

st.warning(
    "**Research demo only.** This is not a medical device and does not provide a "
    "diagnosis or treatment advice. The model was trained on synthetic data and is "
    "not clinically validated. Always consult a qualified healthcare professional "
    "about any health concern."
)

with st.form("risk_form"):
    st.subheader("Patient vitals")

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age (years)", min_value=15, max_value=55, value=25, step=1)
        systolic = st.number_input(
            "Systolic blood pressure (mmHg)", min_value=90, max_value=160, value=120, step=1
        )
        diastolic = st.number_input(
            "Diastolic blood pressure (mmHg)", min_value=60, max_value=100, value=80, step=1
        )
    with col2:
        bs = st.number_input(
            "Blood sugar (mmol/L)", min_value=6.0, max_value=19.0, value=7.0, step=0.1
        )
        temp = st.number_input(
            "Body temperature (\u00b0F)", min_value=98.0, max_value=103.0, value=98.6, step=0.1
        )
        heart_rate = st.number_input(
            "Heart rate (bpm)", min_value=60, max_value=100, value=70, step=1
        )

    submitted = st.form_submit_button("Analyze risk", use_container_width=True)

if submitted:
    values = {
        "Age": age,
        "SystolicBP": systolic,
        "DiastolicBP": diastolic,
        "BS": bs,
        "BodyTemp": temp,
        "HeartRate": heart_rate,
    }

    predicted_class, probabilities = predict_one(model, values)
    label = INT_TO_LABEL[predicted_class]

    st.divider()
    st.subheader("Estimated risk category")
    st.markdown(f"### {label}")

    prob_cols = st.columns(3)
    for col, risk_label in zip(prob_cols, ["Low risk", "Mid risk", "High risk"]):
        col.metric(risk_label, f"{probabilities[risk_label] * 100:.0f}%")

    if predicted_class == 2:
        st.error(
            "The inputs follow an elevated-risk pattern. Please discuss them with a "
            "healthcare professional. This result is a screening signal, not a diagnosis."
        )
    elif predicted_class == 1:
        st.warning(
            "The inputs follow a moderate-risk pattern. Routine monitoring and a "
            "follow-up with a healthcare professional are advisable."
        )
    else:
        st.success(
            "The inputs follow a lower-risk pattern. Continue routine antenatal care; "
            "this result does not rule out complications."
        )

    st.caption(
        "Model: random forest trained on 1,500 synthetic records. On a 50-row real-data "
        "sample it reaches 64% accuracy (40% majority-class baseline). See the README "
        "for the full evaluation and limitations."
    )

with st.expander("About the model and its limitations"):
    st.markdown(
        """
* **Inputs:** age, systolic and diastolic blood pressure, blood sugar, body
  temperature and heart rate.
* **Training data:** 1,500 synthetic records generated to resemble the public
  UCI Maternal Health Risk dataset. The generator is not part of this repository.
* **Why the demo reports near-100% accuracy on synthetic data:** the generated
  classes are almost linearly separable, so the score mostly measures the
  generator, not clinical skill.
* **Real-data check:** on 50 held-out real records the model reaches 64%
  accuracy and 53% recall for the high-risk class. That sample is small, but it
  is the more meaningful number.
* **Intended use:** teaching, portfolio demonstration and discussion about ML in
  health. Not for triage, diagnosis or treatment decisions.
        """
    )
