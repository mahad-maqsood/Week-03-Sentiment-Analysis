from pathlib import Path

import joblib

import streamlit as st

from preprocessing import preprocess_text

MODEL_PATH = Path(__file__).with_name("trained_sentiment_model.joblib")

st.set_page_config(page_title="AI-Powered Restaurant Sentiment Analyzer")

st.markdown(
    """
    <style>
    .stApp { background-color: #FFF7ED; color: #3B1F1A; }
    h1 { color: #B4232A !important; }
    label p { color: #3B1F1A !important; }
    textarea { background-color: #FFFFFF !important; color: #3B1F1A !important; -webkit-text-fill-color: #3B1F1A !important; }
    .stButton button { background-color: #B4232A; color: #FFFFFF; border: none; }
    h3 { color: #3B1F1A !important; }
   [data-testid="stText"], [data-testid="stText"] * { color: #3B1F1A !important; }
   .stApp hr { background-color: #000000 !important; border-color: #000000 !important; }
    textarea { caret-color: #B4232A !important; }
    [data-testid="stAlertContentWarning"] p { color: #B4232A !important; }
    .stButton button:hover { background-color: #861A20 !important; }
    .stButton button:hover p { color: #FFFFFF !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AI-Powered Restaurant Sentiment Analyzer")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("trained_sentiment_model.joblib was not found.")
    st.stop()

def clear():
    st.session_state.review = ""
    st.session_state.result = None    

model = load_model()

review = st.text_area(
    "Enter Review:",
    key="review",
    height=50,
    placeholder="The food is delicious.",
)

left, right = st.columns(2)
analyze = left.button("Analyze Sentiment", type="primary", width="stretch")
right.button("Reset", on_click=clear, width="stretch",type="secondary")

if analyze:
    text = preprocess_text(review)
    st.session_state.result = None
    if not text:
        st.warning("Please enter a review containing some words.")
    elif model.named_steps["tfidf"].transform([text]).nnz == 0:
        st.warning("The model doesn't know any of these words.")
    else:
        probabilities = model.predict_proba([text])[0]
        best = probabilities.argmax()
        st.session_state.result = (review, model.classes_[best], probabilities[best])

if st.session_state.get("result"):
    text, label, confidence = st.session_state.result
    st.subheader("Result")
    st.text(text)
    show = {"Positive": st.success, "Neutral": st.info, "Negative": st.error}[label]
    show(f"**{label} Sentiment**")
    st.progress(float(confidence), text=f"Confidence: {confidence:.1%}")
    if confidence < 0.6:
        st.caption("The model is not very sure about this one.")