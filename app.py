import os
import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.initializers import Orthogonal

# -----------------------------
# Load model & tokenizer
# -----------------------------
@st.cache_resource
def load_assets():
    with open("tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    model_path = "next_word_predictor_model.keras"
    custom_objects = {
        "Orthogonal": Orthogonal,
        "OrthogonalInitializer": Orthogonal,
    }

    try:
        model = load_model(model_path, compile=False)
    except Exception:
        try:
            model = load_model(
                model_path,
                custom_objects=custom_objects,
                compile=False,
                safe_mode=False,
            )
        except Exception as e:
            if os.path.exists("model.weights.h5"):
                # Optional fallback: rebuild architecture if needed and load weights
                raise RuntimeError(
                    f"Failed to load {model_path}. Add architecture rebuild for model.weights.h5."
                ) from e
            raise

    return model, tokenizer


model, tokenizer = load_assets()
MAX_SEQUENCE_LEN = 98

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
