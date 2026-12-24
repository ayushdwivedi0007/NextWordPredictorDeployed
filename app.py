import os
import pickle
import urllib.request
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MODEL_PATH = "next_word_predictor_model.h5"
MODEL_URL = (
    "https://github.com/ayushdwivedi0007/NextWordPredictorDeployed/"
    "releases/download/v1.0/next_word_predictor_model.h5"
)
MAX_SEQUENCE_LEN = 98


def _download_model_if_needed(dest_path: str, url: str) -> None:
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1_000_000:
        return

    tmp_path = f"{dest_path}.part"
    try:
        urllib.request.urlretrieve(url, tmp_path)
        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) < 1_000_000:
            raise RuntimeError(
                f"Downloaded model from {url} looks incomplete or missing."
            )
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# -----------------------------
# Load model & tokenizer
# -----------------------------
@st.cache_resource
def load_assets():
    with open("tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    _download_model_if_needed(MODEL_PATH, MODEL_URL)
    model = load_model(MODEL_PATH, compile=False)
    return model, tokenizer


model, tokenizer = load_assets()

# -----------------------------
# Prediction function
# -----------------------------
def predict_next_words(seed_text, top_k=3):
    token_list = tokenizer.texts_to_sequences([seed_text])[0]
    if len(token_list) == 0:
        return ["No prediction available"]

    padded = pad_sequences([token_list], maxlen=MAX_SEQUENCE_LEN, padding="pre")
    probs = model.predict(padded, verbose=0)[0]

    top_indices = probs.argsort()[-top_k:][::-1]
    index_word = {v: k for k, v in tokenizer.word_index.items()}

    suggestions = []
    for idx in top_indices:
        word = index_word.get(int(idx))
        if word:
            suggestions.append(word)
    return suggestions

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Next Word Predictor", layout="wide")

st.markdown(
    """
    <div style="
        position: absolute;
        top: 10px;
        right: 20px;
        font-size: 20px;
        font-weight: bold;
        color: #1f77b4;
        text-decoration: underline;
        z-index: 1000;
    ">
        Ayush Dwivedi
    </div>
    """,
    unsafe_allow_html=True,
)

st.title("🤔 Next Word Predictor (LSTM)")
st.markdown("Type a few words, and the model will predict the next words.")

user_input = st.text_area("Enter your sentence:", height=100)
top_k = st.slider("Number of suggestions:", min_value=1, max_value=10, value=3)

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        suggestions = predict_next_words(user_input, top_k=top_k)
        st.success("Predicted Next Word(s):")
        for i, word in enumerate(suggestions, 1):
            st.write(f"{i}. {word}")
