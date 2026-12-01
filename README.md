# Synent Technologies Internship — Data Science Track

## Task 4: Sentiment Analysis on Social Media Data

**Author:** MD. Saif Siam

## Problem Statement

Can a computer read a tweet and tell whether the feeling behind it is positive or negative?
Businesses want this to understand what customers think about their products, and social
media produces millions of opinions every day. In this project we build two machine-learning
models that classify tweets as **positive** or **negative**, and compare which one works better.

## Dataset Details

- **Source:** Sentiment140, Stanford University — https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip
- **Full data:** 1,600,000 tweets, exactly balanced — 800,000 negative (`target = 0`) and 800,000 positive (`target = 4`).
- **Columns used:** `target` (0 = negative, 4 = positive) and `text` (the tweet).
- **Sampling:** 1.6 million tweets is too many to train on quickly, so we took a **balanced random sample of 100,000 tweets — 50,000 negative + 50,000 positive** (`random_state = 42`). After cleaning, 522 tweets became empty (they contained only a link or a mention) and were removed, leaving **99,478 tweets**. The sample is saved as `sentiment140_sample_100k.csv`.
- **Split:** 80% train (79,582 tweets) / 20% test (19,896 tweets), stratified so both classes stay equal.

## Approach

1. **Load** the Sentiment140 training file (latin-1 encoding, no header row).
2. **Sample** 50,000 tweets per class, shuffled with `random_state = 42`.
3. **Text preprocessing** (NLTK) on every tweet:
   - lowercase
   - remove URLs and @mentions
   - remove the `#` symbol but keep the word (`#happy` → `happy`)
   - remove numbers and punctuation
   - tokenize with `word_tokenize`
   - remove English stopwords
   - lemmatize with `WordNetLemmatizer`
4. **TF-IDF vectorization:** `max_features = 5000`, `ngram_range = (1, 2)` — fitted on the training tweets only, so the test tweets stay truly unseen.
5. **Models trained:**
   - Multinomial Naive Bayes
   - Logistic Regression (`max_iter = 1000`)
6. **Evaluation:** accuracy, precision, recall, F1-score, classification reports and confusion matrices on the 19,896 test tweets.
7. **Visuals:** sentiment distribution bar chart, confusion-matrix heatmaps, and one word cloud per class.

## Results

Test set: 19,896 tweets (9,955 negative, 9,941 positive).

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Naive Bayes | 0.7479 | 0.7479 | 0.7479 | 0.7479 |
| **Logistic Regression** | **0.7624** | **0.7627** | **0.7624** | **0.7623** |

**Better model: Logistic Regression** — accuracy 76.24%, F1-score 0.7623.

Confusion matrices (rows = true label, columns = predicted label; order: negative, positive):

- Logistic Regression: 7,412 true negatives, 7,756 true positives, 2,185 missed positives, 2,543 false positives.
- Naive Bayes: 7,477 true negatives, 7,403 true positives, 2,538 missed positives, 2,478 false positives.

Per-class detail (Logistic Regression): negative precision 0.77 / recall 0.74; positive precision 0.75 / recall 0.78.

**Top 10 words — positive tweets:** good (3,787), day (3,427), love (3,056), quot (2,786), like (2,460), get (2,316), lol (2,314), time (2,179), thanks (2,167), got (2,070).

**Top 10 words — negative tweets:** day (3,231), get (3,063), work (3,006), go (2,942), like (2,616), got (2,383), today (2,366), want (2,192), miss (2,037), back (2,007).

**Findings:** Logistic Regression beats Naive Bayes by about 1.5 percentage points on accuracy.
Positive tweets are full of warm words — *good, love, thanks* — while negative tweets talk more
about *work, want, miss*. One data quirk: "quot" in the positive top words is a leftover of the
HTML code `&quot;` (a quotation mark) in the raw tweets. **Limitation:** a word-count model
cannot understand sarcasm ("yeah, great..."), slang, or double negatives ("not bad"), and it
learned from only 100,000 of the 1.6 million tweets.

## How to Run

```bash
# 1. Use the project virtual environment (from the synent-internship folder)
~/workspace/synent-internship/.venv/bin/jupyter notebook

# 2. Open sentiment_analysis.ipynb and run all cells top to bottom.
```

First-time setup (only if the environment is fresh):

```bash
~/workspace/synent-internship/.venv/bin/pip install nltk wordcloud
~/workspace/synent-internship/.venv/bin/python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt_tab'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

The notebook also works in Google Colab: upload the notebook, the CSV file and the
`nltk_data` folder, or let the setup cell download the NLTK data automatically.

## Files

| File | What it is |
|---|---|
| `sentiment_analysis.ipynb` | The full notebook (executed, with all outputs and charts) |
| `README.md` | This file |
| `training.1600000.processed.noemoticon.csv` | Full Sentiment140 training data (1.6M tweets) |
| `sentiment140_sample_100k.csv` | The balanced 100,000-tweet sample used for training |
| `trainingandtestdata.zip` | Original Stanford download |
| `charts/sentiment_distribution.png` | Bar chart of the sample's class balance |
| `charts/confusion_matrices.png` | Confusion-matrix heatmaps for both models |
| `charts/wordcloud_positive.png` | Word cloud of positive tweets |
| `charts/wordcloud_negative.png` | Word cloud of negative tweets |
| `nltk_data/` | NLTK data (stopwords, punkt_tab, wordnet) used by the notebook |
| `metrics.json` | Machine-readable copy of the results |
| `build_notebook.py` | Script that generated the notebook structure |
