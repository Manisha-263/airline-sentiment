"""
Streamlit app: Twitter US Airline Sentiment Classifier
Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocess import clean_text

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "sentiment_model.joblib"
VECTORIZER_PATH = BASE_DIR / "model" / "tfidf_vectorizer.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

EMOJI = {"negative": "😡", "neutral": "😐", "positive": "😊"}

EXAMPLES = {
    "Positive example": "Amazing crew! Friendly staff and we landed 20 minutes early. Thank you!",
    "Negative example": "Worst experience ever. Flight delayed 4 hours and they lost my luggage.",
    "Neutral example": "Is there a direct flight from Austin to Phoenix tomorrow?",
}

st.set_page_config(page_title="Airline Tweet Sentiment", page_icon="✈️", layout="centered")


@st.cache_resource
def load_artifacts():
    """Load the saved model + vectorizer once (no retraining needed)."""
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    metrics = {}
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())
    return model, vectorizer, metrics


def get_probabilities(model, features):
    """Return (probabilities, is_true_probability).
    LinearSVC has no predict_proba, so we convert its decision scores with softmax."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[0], True
    scores = model.decision_function(features)[0]
    exp = np.exp(scores - scores.max())
    return exp / exp.sum(), False


def set_example(text):
    st.session_state["tweet"] = text


# ------------------------------------------------------------------ UI
st.title("✈️ Airline Tweet Sentiment Classifier")
st.write("Type or paste a tweet about an airline and the model will predict whether "
         "the sentiment is **Negative**, **Neutral** or **Positive**.")

try:
    model, vectorizer, metrics = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `notebook.ipynb` first so that the `model/` "
             "folder contains `sentiment_model.joblib` and `tfidf_vectorizer.joblib`.")
    st.stop()

with st.sidebar:
    st.header("About")
    st.write("Multiclass sentiment classification on the **Twitter US Airline Sentiment** dataset "
             "(TF-IDF + machine learning).")
    if metrics:
        st.markdown(f"**Model:** {metrics.get('best_model', 'N/A')}")
        st.markdown(f"**Test accuracy:** {metrics.get('accuracy', 0):.1%}")
        st.markdown(f"**Macro F1:** {metrics.get('f1_macro', 0):.3f}")
        st.markdown(f"**Classes:** {', '.join(c.capitalize() for c in metrics.get('classes', []))}")
    st.caption("NLP Semester Project")

st.subheader("Try an example")
cols = st.columns(len(EXAMPLES))
for col, (label, text) in zip(cols, EXAMPLES.items()):
    col.button(label, on_click=set_example, args=(text,), use_container_width=True)

user_text = st.text_area("Enter a tweet:", key="tweet", height=130,
                         placeholder="e.g. @united my flight was delayed again and nobody helped...")

if st.button("Predict Sentiment", type="primary"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(user_text)
        if not cleaned:
            st.warning("After cleaning, no meaningful words were left. Please write a longer sentence.")
        else:
            features = vectorizer.transform([cleaned])
            probs, is_true_prob = get_probabilities(model, features)
            classes = list(model.classes_)
            best = int(np.argmax(probs))
            label = classes[best]
            confidence = float(probs[best])

            message = f"{EMOJI.get(label, '')}  Predicted sentiment: **{label.upper()}**"
            if label == "negative":
                st.error(message)
            elif label == "positive":
                st.success(message)
            else:
                st.info(message)

            st.metric("Confidence" if is_true_prob else "Relative confidence", f"{confidence:.1%}")
            if confidence < 0.5:
                st.caption("⚠️ The model is not very sure about this one.")

            st.subheader("Probability for each class")
            for cls, p in zip(classes, probs):
                st.write(f"{EMOJI.get(cls, '')} {cls.capitalize()} - {p:.1%}")
                st.progress(float(p))

            prob_df = pd.DataFrame({"Probability": probs}, index=[c.capitalize() for c in classes])
            st.bar_chart(prob_df)

            if not is_true_prob:
                st.caption("Scores are scaled decision values (this model does not output true probabilities).")

            with st.expander("See the cleaned text the model actually used"):
                st.code(cleaned)

st.divider()
st.caption("Note: trained on English airline tweets only; it can be wrong on sarcasm and on topics outside airlines.")
