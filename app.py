import os
import pickle
import urllib.request
import h5py
import numpy as np
import streamlit as st
from tensorflow.keras.layers import Dense, Embedding, LSTM
from tensorflow.keras.models import Sequential, load_model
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


def _infer_shapes_from_h5(h5_path: str, vocab_size: int) -> tuple[int, int]:
    emb_dim = 100
    lstm_units = 150

    with h5py.File(h5_path, "r") as f:
        datasets = []
        f.visititems(
            lambda name, obj: datasets.append((name, obj.shape))
            if hasattr(obj, "shape")
            else None
        )

        for name, shape in datasets:
            lower = name.lower()
            if "embedding" in lower and len(shape) == 2:
                if shape[0] == vocab_size:
                    emb_dim = int(shape[1])
            if ("recurrent_kernel" in lower or "lstm_cell" in lower) and len(shape) == 2:
                # Shape is usually (units, 4 * units)
                if shape[1] % 4 == 0:
                    lstm_units = int(shape[0])
                    break

    return emb_dim, lstm_units


def _build_model(vocab_size: int, emb_dim: int, lstm_units: int, max_seq_len: int) -> Sequential:
    return Sequential(
        [
            Embedding(input_dim=vocab_size, output_dim=emb_dim, input_length=max_seq_len),
            LSTM(lstm_units),
            Dense(vocab_size, activation="softmax"),
        ]
    )


def _load_weights_from_h5(model: Sequential, h5_path: str) -> None:
    try:
        model.load_weights(h5_path)
        return
    except Exception:
        pass

    with h5py.File(h5_path, "r") as f:
        root = f["model_weights"] if "model_weights" in f else f

        # Collect datasets grouped by top-level Keras layer name
        grouped = {}
        def collect(name, obj):
            if hasattr(obj, "shape"):
                top = name.split("/")[0]
                grouped.setdefault(top, []).append((name, obj[()]))

        root.visititems(collect)

        for layer in model.layers:
            candidates = grouped.get(layer.name)
            if not candidates:
                continue

            # Order kernel, recurrent_kernel, bias deterministically for LSTM/Dense
            def sort_key(item):
                n = item[0].lower()
                if "embeddings" in n:
                    return 0
                if "kernel" in n and "recurrent" not in n:
                    return 1
                if "recurrent_kernel" in n:
                    return 2
                if "bias" in n:
                    return 3
                return 4

            weights = [arr for _, arr in sorted(candidates, key=sort_key)]
            try:
                layer.set_weights(weights)
            except Exception:
                pass


# -----------------------------
# Load model & tokenizer
# -----------------------------
@st.cache_resource
def load_assets():
    with open("tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    _download_model_if_needed(MODEL_PATH, MODEL_URL)

    try:
        model = load_model(MODEL_PATH, compile=False)
    except ValueError:
        vocab_size = len(tokenizer.word_index) + 1
        emb_dim, lstm_units = _infer_shapes_from_h5(MODEL_PATH, vocab_size)
        model = _build_model(vocab_size, emb_dim, lstm_units, MAX_SEQUENCE_LEN)
        _load_weights_from_h5(model, MODEL_PATH)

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
