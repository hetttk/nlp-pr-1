# nlp_utils.py
# common helper code, used by both the notebook and the streamlit app
# so that cleaning is exactly the same everywhere

import re
import nltk
from nltk.corpus import stopwords


def download_nltk_data():
    """download the nltk stuff we need (quietly, ignore errors)"""
    for name in ["stopwords", "punkt", "punkt_tab", "vader_lexicon",
                 "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
        try:
            nltk.download(name, quiet=True)
        except Exception:
            pass


download_nltk_data()

NEGATIONS = {"no", "not", "nor", "never"}


def get_stop_words():
    # english stopwords but keep the negation words
    try:
        sw = set(stopwords.words("english"))
    except LookupError:
        download_nltk_data()
        sw = set(stopwords.words("english"))
    return sw - NEGATIONS - {"don", "didn", "doesn", "isn", "wasn", "couldn", "wouldn", "won", "aren", "haven", "hasn", "shouldn"}


STOP_WORDS = get_stop_words()


def clean_text(s):
    """clean one tweet. order matters: urls and mentions go BEFORE punctuation"""
    s = str(s).lower()
    s = re.sub(r"https?://\S+", " ", s)       # urls
    s = re.sub(r"@\w+", " ", s)               # @mentions
    s = re.sub(r"#(\w+)", r"\1", s)           # hashtag -> keep the word
    s = s.replace("can't", "can not").replace("won't", "will not")   # irregular ones
    s = re.sub(r"n't\b", " not", s)           # don't -> do not  (keeps the negation)
    s = re.sub(r"[^a-z\s]", " ", s)           # numbers, punctuation, emojis
    s = re.sub(r"\s+", " ", s).strip()        # extra spaces
    return s


def tokenize(s, remove_stop=True):
    tokens = s.split()
    if remove_stop:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return tokens


# ---------- heuristic approach (my own small lexicon) ----------
POS_WORDS = {
    "thanks", "thank", "great", "good", "awesome", "amazing", "best", "love", "loved",
    "friendly", "helpful", "excellent", "perfect", "smooth", "fast", "quick", "easy",
    "comfortable", "nice", "happy", "wonderful", "appreciate", "appreciated", "kudos",
    "fantastic", "polite", "kind", "pleasant", "super", "brilliant", "impressed",
    "efficient", "professional", "resolved", "enjoyed", "recommend", "welcome",
}

NEG_WORDS = {
    "delay", "delayed", "delays", "late", "lost", "rude", "cancelled", "canceled", "worst", "terrible", "awful", "bad", "horrible", "waiting", "wait",
    "stuck", "angry", "disappointed", "disappointing", "unacceptable", "broken",
    "missed", "never", "refund", "complaint", "ridiculous", "pathetic", "hours",
    "overbooked", "damaged", "poor", "hate", "useless", "worse", "fail", "failed",
    "waste", "nightmare", "stranded", "unhappy",
}

# "never" is a negation so it should not be in the negative list
NEG_WORDS.discard("never")


def heuristic_sentiment(text, return_score=False):
    """count positive / negative words, flip if one of previous 2 words is a negation"""
    words = clean_text(text).split()
    score = 0
    for i, w in enumerate(words):
        val = 0
        if w in POS_WORDS:
            val = 1
        elif w in NEG_WORDS:
            val = -1
        if val != 0:
            prev = words[max(0, i - 2):i]
            if any(p in NEGATIONS for p in prev):
                val = -val
            score += val
    if score > 0:
        label = "positive"
    elif score < 0:
        label = "negative"
    else:
        label = "neutral"
    if return_score:
        return label, score
    return label


def vader_sentiment(text, analyzer):
    """vader on the RAW text (it is made for social media), compound thresholds 0.05"""
    comp = analyzer.polarity_scores(str(text))["compound"]
    if comp >= 0.05:
        return "positive"
    if comp <= -0.05:
        return "negative"
    return "neutral"
