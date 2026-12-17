# ✈️ Airline Tweet Sentiment Analyzer

### 🔴 Live app: **PASTE_YOUR_STREAMLIT_URL_HERE**
### 🎥 Video: **PASTE_YOUR_VIDEO_LINK_HERE** (see the Video section)

> NLP Practical Report 1 (PR 1) | Red & White Skill Education | Natural Language Processing
> By **Het** (BCA, AI/ML)

How do you teach a computer to tell if a customer is happy or angry? In this project I took about 14,600 real, messy tweets sent to US airlines and built a full NLP pipeline, from raw text all the way to a web app that anyone can open and try. I also compared **three different approaches** (my own rules, a ready-made tool and machine learning) to see which one really works best, and the answer was not what I expected at the start.

---

## 📦 Dataset
**Twitter US Airline Sentiment** (originally from CrowdFlower / Figure Eight), taken from Kaggle:
https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

- About 14,640 tweets from February 2015 about six US airlines, labelled **negative / neutral / positive** by human contributors.
- I use only 3 columns: `text`, `airline_sentiment`, `airline` (the airline is used only for EDA, never as a model feature).
- Strongly imbalanced: about **63% negative, 21% neutral, 16% positive**. So I use **macro-F1** as the main metric, because accuracy alone is misleading.
- After removing duplicate rows I had **14,452 tweets**, split 80/20 (stratified, `random_state=42`) into 11,561 train and 2,891 test tweets.
- The raw CSV is **not** in this repo. Download `Tweets.csv` from the Kaggle link and put it next to the notebook to re-run it.

---

## 🧭 Pipeline summary

```
raw tweet -> RegEx cleaning -> tokenisation -> stop-words (keep negations)
          -> features (BoW / TF-IDF / N-grams / Word2Vec)
          -> classifier -> evaluation -> saved pipeline -> Streamlit app
```

| Stage | What I did |
|---|---|
| Cleaning | lowercase, remove URLs and @mentions, keep the hashtag word, expand `n't`, remove numbers/punctuation, collapse spaces |
| Tokenisation | `nltk.word_tokenize` / split |
| Stop-words | NLTK list **but I kept** `no`, `not`, `nor`, `never` (and short forms like `don`, `isn`) because removing them can flip the meaning |
| Split | stratified 80/20 **before** fitting any vectoriser or Word2Vec (no leakage) |
| Model | TF-IDF (1-2 grams) + Logistic Regression with `class_weight='balanced'` inside one sklearn `Pipeline` |
| Deployment | Streamlit app, model saved with `joblib` |

---

## 📊 Results: all approaches compared

All numbers are on the same 2,891-tweet test set.

| Approach | Features | Classifier | Accuracy | Macro-F1 | Precision (neg) | Recall (pos) |
|---|---|---|---|---|---|---|
| Heuristic | my own lexicon (76 words) | rules | 0.539 | 0.553 | 0.933 | 0.659 |
| API-based | VADER compound score | no training | 0.543 | 0.509 | 0.899 | 0.852 |
| BoW | CountVectorizer | Naive Bayes | 0.759 | 0.657 | 0.769 | 0.548 |
| BoW | CountVectorizer | Logistic Regression | 0.764 | 0.715 | 0.893 | 0.728 |
| TF-IDF | unigrams | Logistic Regression | 0.765 | 0.716 | 0.888 | 0.724 |
| **N-gram** | **TF-IDF (1,2)** | **Logistic Regression** | **0.786** | **0.733** | 0.883 | 0.730 |
| N-gram | TF-IDF (1,2) | Linear SVM | 0.792 | 0.727 | 0.852 | 0.683 |
| Word2Vec | averaged Skip-gram vectors | Logistic Regression | 0.720 | 0.669 | 0.869 | 0.689 |
| POS-filtered | TF-IDF (1,2), only JJ/RB/VB + negations | Logistic Regression | 0.702 | 0.639 | 0.859 | 0.630 |

**Best: TF-IDF (1,2) + Logistic Regression, macro-F1 = 0.733.** 5-fold cross-validation on the training data gave 0.739 (std 0.004), very close to the test score, so the result is stable and not a lucky split.

Things I found interesting:
- Rules and VADER only reach about 54% accuracy, worse than just always guessing "negative" (about 63%). They have good precision on negative but miss many negative tweets and call them neutral.
- BoW and TF-IDF were almost the same here, bigrams helped a little.
- Word2Vec was *worse* than TF-IDF because my corpus is small (about 191 thousand tokens).
- POS filtering **hurt** (0.733 to 0.639), because nouns like `bag`, `service`, `hold` carry a lot of the signal.

---

## 📚 Topics used (short explanations)

- **RegEx cleaning:** patterns like `https?://\S+` (URLs), `@\w+` (mentions) and `#(\w+)` (keep the hashtag word). Order matters: URLs and mentions are removed before punctuation.
- **Heuristic approach:** a hand-made lexicon of airline words (`delay`, `lost`, `rude` vs `thanks`, `great`, `friendly`) with negation flipping if `not/no/never` appears in the previous two words.
- **API-based approach:** NLTK VADER on the raw tweets. Cloud APIs (Google, AWS, Azure) work the same way but need an account, key and billing, so I only describe them.
- **Bag-of-Words:** counts words per document. It ignores word order, so "good, not bad" and "bad, not good" look the same. I built it by hand and matched it with `CountVectorizer`.
- **TF-IDF:** `tf * (ln(N/df) + 1)`. Words in every document get a low weight. I built it by hand and matched `TfidfVectorizer(smooth_idf=False, norm=None)` with `np.allclose`. The default version differs because of smoothing and L2 normalisation.
- **N-grams:** word pairs/triples like `on hold` or `customer service`. Vocabulary grows fast: 9,949 (1-gram), 85,571 (1-2 gram), 212,725 (1-3 gram).
- **Word2Vec (CBoW and Skip-gram):** dense 100-dimensional word vectors learned from context. CBoW predicts the centre word from context, Skip-gram predicts the context from the centre word. Trained with `seed=42, workers=1`.
- **Text classification pipeline:** vectoriser and classifier in one sklearn `Pipeline`, so there is no leakage and deployment is easy.
- **POS tagging:** NLTK averaged-perceptron tagger. It makes mistakes on lowercase tweets (for example tagging `book` as a noun in "to book a flight").

---

## 🖼️ Screenshots

| Screenshot | Caption |
|---|---|
| `screenshots/1_positive_prediction.png` | Positive tweet predicted by the ML model with class probabilities |
| `screenshots/2_negative_prediction.png` | Negative tweet predicted by the ML model |
| `screenshots/3_negation_prediction.png` | A negation example ("not happy... not good") handled correctly |
| `screenshots/4_pos_expander.png` | POS tags section of the app |
| `screenshots/5_eda_plots.png` | EDA: class counts, sentiment by airline, tweet length |
| `screenshots/6_top_words.png` | Top 15 words for negative vs positive tweets |
| `screenshots/7_heuristic_vs_vader_confusion.png` | Confusion matrices of the heuristic and VADER |
| `screenshots/8_feature_size_experiment.png` | Vocabulary size and memory vs n-gram range and max_features |
| `screenshots/9_word2vec_pca.png` | PCA of the 60 most frequent Skip-gram vectors |
| `screenshots/10_baseline_confusion_matrix.png` | Confusion matrix of the final TF-IDF + LogReg pipeline |
| `screenshots/11_approach_comparison_chart.png` | Macro-F1 of all six approaches |
| `screenshots/12_pos_distribution.png` | POS shares (adjective, adverb, verb, noun) by sentiment |

---

## 🚀 How to run locally

```bash
git clone PASTE_YOUR_REPO_URL_HERE
cd PASTE_YOUR_REPO_FOLDER_NAME
pip install -r requirements.txt
streamlit run app.py
```

To re-run the notebook: download `Tweets.csv` from Kaggle into this folder, then `pip install jupyter gensim matplotlib seaborn` and run `NLP_PR1.ipynb` (Restart and Run All). It also writes `sentiment_model.joblib`.

**Robustness tests I ran on the app:** empty input (warning), only emojis (warning, nothing left after cleaning), an all-caps angry tweet (negative), a negation ("not happy... not good at all", negative), a URL-only tweet (warning), and a very long input (cut to 500 characters with a message). The NLTK data is downloaded at start-up inside `try/except`.

---

## 📁 Repository structure

```
app.py                  Streamlit app
nlp_utils.py            clean_text, lexicon, heuristic and VADER helpers (shared by notebook and app)
sentiment_model.joblib  saved TF-IDF + Logistic Regression pipeline
NLP_PR1.ipynb           notebook with Tasks 1 to 8 (all outputs included)
NLP_PR1.html            HTML export of the notebook
requirements.txt        pinned versions
screenshots/            app and analysis screenshots
README.md               this file
```

---

## 🎥 Video

Video explanation (face + screen, 5 to 10 minutes): **PASTE_YOUR_VIDEO_LINK_HERE**

---

## 🛠️ Tools and versions

| Tool | Version |
|---|---|
| Python | 3.12 |
| scikit-learn | 1.9.1 (**the saved model needs this exact version**) |
| NLTK | 3.10.4 |
| Streamlit | 1.68.0 |
| pandas / numpy / joblib | 3.0.6 / 2.5.4 / 1.6.0 |
| gensim (notebook only) | 4.4.0 |

---

## ⚠️ Honest limitations
- Sarcasm and polite complaints are hard: "my wife is stuck, any chance she can get a flight out?" was predicted neutral.
- My cleaning removes emojis, which carry feeling, so an emoji-only tweet cannot be judged by the ML model.
- Neutral vs negative is the most confused pair (the biggest error group).
- A Transformer model like BERT would probably handle negation and sarcasm much better, but that is outside this practical.

## 🙏 Credits
Dataset by CrowdFlower / Figure Eight on Kaggle (educational use). Libraries: scikit-learn, NLTK, gensim, Streamlit, pandas, matplotlib.
