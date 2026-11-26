import os
import streamlit as st
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MovieSense | Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "bert_sentiment_model"
)

MAX_LENGTH = 128

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 3. LOAD MODEL AND TOKENIZER
# ==========================================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model.to(device)
    model.eval()

    return tokenizer, model


# ==========================================
# 4. SENTIMENT PREDICTION
# ==========================================

def predict_sentiment(review, tokenizer, model):

    inputs = tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        predicted_class = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = probabilities[
            0, predicted_class
        ].item()

    sentiment = (
        "Positive" if predicted_class == 1
        else "Negative"
    )

    return sentiment, confidence


# ==========================================
# 5. APPLICATION TITLE
# ==========================================

st.title("MovieSense")

st.subheader(
    "BERT-Based Movie Review Sentiment Analysis"
)

st.write(
    "Analyze movie reviews and identify their sentiment "
    "using a fine-tuned BERT model."
)

st.divider()


# ==========================================
# 6. REVIEW INPUT
# ==========================================

st.header("Enter Your Movie Review")

review = st.text_area(
    "Movie Review",
    placeholder=(
        "Write or paste your movie review here..."
    ),
    height=180,
    label_visibility="collapsed"
)

st.write("")


# ==========================================
# 7. ANALYZE BUTTON
# ==========================================

analyze = st.button(
    "Analyze Sentiment",
    type="primary",
    use_container_width=True
)


# ==========================================
# 8. DISPLAY PREDICTION
# ==========================================

if analyze:

    if not review.strip():

        st.warning(
            "Please enter a movie review before analyzing."
        )

    else:

        try:

            with st.spinner(
                "Analyzing your review..."
            ):

                tokenizer, model = load_model()

                sentiment, confidence = predict_sentiment(
                    review,
                    tokenizer,
                    model
                )

            st.divider()

            st.header("Analysis Result")

            # Display prediction

            if sentiment == "Positive":

                st.success(
                    "😊 Positive Review",
                    icon="🟢"
                )

                st.write(
                    "The model predicts that this movie review "
                    "expresses a positive sentiment."
                )

            else:

                st.error(
                    "😞 Negative Review",
                    icon="🔴"
                )

                st.write(
                    "The model predicts that this movie review "
                    "expresses a negative sentiment."
                )

            st.write("")

            # Confidence score

            st.subheader("Prediction Confidence")

            st.metric(
                label="Confidence Score",
                value=f"{confidence * 100:.2f}%"
            )

            st.progress(confidence)

            st.caption(
                f"The model is {confidence * 100:.2f}% confident "
                f"in its {sentiment.lower()} prediction."
            )

            st.divider()

            # Model details

            st.subheader("Model Information")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Model", "BERT")

            with col2:
                st.metric("Prediction", sentiment)

            with col3:
                st.metric("Max Length", "128")

        except Exception as e:

            st.error(
                f"Error while analyzing the review: {e}"
            )


# ==========================================
# 9. ABOUT PROJECT
# ==========================================

st.divider()

with st.expander("About This Project"):

    st.write(
        "MovieSense is a movie review sentiment analysis "
        "application developed using BERT."
    )

    st.write("**Technologies Used**")

    st.markdown("""
    - Python
    - BERT
    - PyTorch
    - Hugging Face Transformers
    - Streamlit
    """)

    st.write("**Sentiment Classification**")

    st.write("Class 0 - Negative Sentiment")

    st.write("Class 1 - Positive Sentiment")

    st.write("**Maximum Sequence Length:** 128")


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "MovieSense | BERT-Based Sentiment Analysis"
)

st.caption(
    "Developed using Python, PyTorch and Streamlit"
)