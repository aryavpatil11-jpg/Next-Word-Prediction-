import os

# Must be set BEFORE importing TensorFlow/Keras
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import streamlit as st
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Embedding, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ============================================================
# Custom layers to handle quantization_config compatibility
# ============================================================

class CustomEmbedding(Embedding):

    @classmethod
    def from_config(cls, config):
        # Remove unsupported parameter from old H5 model
        config.pop("quantization_config", None)

        return super().from_config(config)


class CustomDense(Dense):

    @classmethod
    def from_config(cls, config):
        # Remove unsupported parameter from old H5 model
        config.pop("quantization_config", None)

        return super().from_config(config)


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Next Word Prediction",
    layout="centered"
)


# ============================================================
# Load Model, Tokenizer and max_len
# ============================================================

@st.cache_resource
def load_resources():

    # Load old H5 model with compatibility classes
    model = load_model(
        "lstm_model.h5",
        custom_objects={
            "Embedding": CustomEmbedding,
            "Dense": CustomDense
        },
        compile=False
    )

    # Load tokenizer
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    # Load maximum sequence length
    with open("max_len.pkl", "rb") as f:
        max_len = pickle.load(f)

    return model, tokenizer, max_len


# Load resources
model, tokenizer, max_len = load_resources()


# ============================================================
# Prediction Function
# ============================================================

def predict_next_word(text):

    # Convert text into token numbers
    sequence = tokenizer.texts_to_sequences([text])[0]

    # Pad sequence
    sequence = pad_sequences(
        [sequence],
        maxlen=max_len - 1,
        padding="pre"
    )

    # Make prediction
    preds = model.predict(
        sequence,
        verbose=0
    )

    # Get index of word with highest probability
    predicted_index = int(np.argmax(preds))

    # Convert index back to word
    predicted_word = tokenizer.index_word.get(
        predicted_index,
        ""
    )

    return predicted_word


# ============================================================
# Streamlit UI
# ============================================================

st.title("🧠 Next Word Prediction (LSTM)")

st.write(
    "Enter a sentence and the model will predict the **next word**."
)


# Text input
user_input = st.text_input(
    "✍️ Enter text:",
    placeholder="Type a sentence here..."
)


# Prediction button
if st.button("Predict Next Word"):

    if not user_input.strip():

        st.warning(
            "Please enter some text."
        )

    else:

        with st.spinner("Predicting..."):

            next_word = predict_next_word(user_input)

        if next_word:

            st.success(
                f"**Predicted Next Word:** {next_word}"
            )

        else:

            st.error(
                "Could not predict the next word "
                "(word not in vocabulary)."
            )


# ============================================================
# Footer
# ============================================================

st.markdown("---")

st.caption(
    "LSTM-based Next Word Prediction using Streamlit"
)