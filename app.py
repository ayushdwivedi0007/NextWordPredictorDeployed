import os
import pickle
import urllib.request
import numpy as np
import streamlit as st
from tensorflow.keras.layers import Dense, Embedding, Input, LSTM
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences

WEIGHTS_PATH = "nwp.weights.h5"
WEIGHTS_URL = (
    "https://github.com/ayushdwivedi0007/NextWordPredictorDeployed/"
    "releases/download/v1.0/nwp.weights.h5"
)
MAX_SEQUENCE_LEN = 98
EMBEDDING_DIM = 100
LSTM_UNITS = 150
VOCAB_SIZE = 8428


def _download_weights_if_needed(dest_path: str, url: str) -> None:
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1_000_000:
        return

    tmp_path = f"{dest_path}.part"
    try:
        urllib.request.urlretrieve(url, tmp_path)
        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) < 1_000_000:
            raise RuntimeError(f"Downloaded weights from {url} look incomplete.")
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _build_functional_model(vocab_size: int, max_seq_len: int) -> Model:
    inputs = Input(shape=(max_seq_len,))
    x = Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM)(inputs)
    x = LSTM(LSTM_UNITS)(x)
    outputs = Dense(vocab_size, activation="softmax")(x)
    return Model(inputs=inputs, outputs=outputs)


# -----------------------------
# Load model & tokenizer
# -----------------------------
@st.cache_resource
def load_assets():
    with open("tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    _download_weights_if_needed(WEIGHTS_PATH, WEIGHTS_URL)

    vocab_size = max(VOCAB_SIZE, len(tokenizer.word_index) + 1)
    model = _build_functional_model(vocab_size, MAX_SEQUENCE_LEN)
    model.load_weights(WEIGHTS_PATH)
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
