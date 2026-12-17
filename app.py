# app.py - Airline Tweet Sentiment Analyzer (NLP PR 1)
import joblib
import nltk
import pandas as pd
import streamlit as st


try:
    for res in ["stopwords", "punkt", "punkt_tab", "vader_lexicon",
                "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
        nltk.download(res, quiet=True)
except Exception:
    pass

from nltk.sentiment import SentimentIntensityAnalyzer
from nlp_utils import clean_text, heuristic_sentiment, vader_sentiment

st.set_page_config(page_title="Airline Tweet Sentiment Analyzer", page_icon="✈️")

MAX_CHARS = 500
EXAMPLES = {
    "Positive example": "Thank you so much, the crew was friendly and the flight landed early!",
    "Negative example": "Stuck on the tarmac for 3 hours and nobody tells us anything. Worst airline ever #fail",
    "Negation example": "I am not happy with the delay, not good at all",
}


@st.cache_resource
def load_model():
    return joblib.load("sentiment_model.joblib")


@st.cache_resource
def load_vader():
    return SentimentIntensityAnalyzer()


model = load_model()
vader = load_vader()

# ---------- sidebar ----------
st.sidebar.title("About")
st.sidebar.write(
    "This app predicts if an airline tweet is **positive, neutral or negative**. "
    "I built it for my NLP practical (PR 1) and compare three approaches: "
    "my own rules, VADER and a trained ML model."
)
st.sidebar.write("**Dataset:** Twitter US Airline Sentiment (Kaggle), about 14,600 tweets.")
st.sidebar.write("**ML model:** TF-IDF (1-2 grams) + Logistic Regression.")

# ---------- main ----------
st.title("✈️ Airline Tweet Sentiment Analyzer")
st.write("Type a tweet (or click an example), choose an approach and press **Predict**.")

if "tweet" not in st.session_state:
    st.session_state["tweet"] = ""

cols = st.columns(3)
for col, (name, text) in zip(cols, EXAMPLES.items()):
    if col.button(name):
        st.session_state["tweet"] = text

tweet = st.text_area("Tweet text", key="tweet", height=120)
approach = st.radio("Approach", ["ML model (TF-IDF + Logistic Regression)", "VADER (API-based)", "Heuristic (my rules)"])

if st.button("Predict", type="primary"):
    text = tweet.strip()

    if text == "":
        st.warning("Please type a tweet first, the box is empty.")
        st.stop()

    if len(text) > MAX_CHARS:
        st.info(f"Your text is longer than {MAX_CHARS} characters, so I only used the first {MAX_CHARS}.")
        text = text[:MAX_CHARS]

    cleaned = clean_text(text)
    st.subheader("Cleaned text")
    st.code(cleaned if cleaned else "(empty)")

    # VADER and the heuristic work on the text itself, but the ML model needs real words
    if cleaned == "" and approach.startswith("ML"):
        st.warning("After cleaning nothing is left (maybe only emojis, numbers or a link), so the ML model has no words to use. Try a tweet with some words.")
        st.stop()

    probs = None
    if approach.startswith("ML"):
        label = model.predict([cleaned])[0]
        probs = pd.Series(model.predict_proba([cleaned])[0], index=model.classes_)
    elif approach.startswith("VADER"):
        label = vader_sentiment(text, vader)
        st.caption("VADER compound score: " + str(vader.polarity_scores(text)["compound"]))
    else:
        label, score = heuristic_sentiment(text, return_score=True)
        st.caption("Heuristic score (positive words minus negative words): " + str(score))

    st.subheader("Prediction")
    if label == "positive":
        st.success("Positive 😊")
    elif label == "negative":
        st.error("Negative 😡")
    else:
        st.warning("Neutral 😐")

    if probs is not None:
        st.subheader("Class probabilities")
        st.bar_chart(probs)

    with st.expander("POS tags of the tweet (NLTK)"):
        try:
            tags = nltk.pos_tag(nltk.word_tokenize(cleaned)) if cleaned else []
            if tags:
                st.table(pd.DataFrame(tags, columns=["word", "POS tag"]))
            else:
                st.write("No words to tag.")
        except Exception as e:
            st.write("Could not tag this text:", e)
