# Multiclass Sentiment Classification of Twitter US Airline Reviews
**Machine Learning + Streamlit** | NLP Semester Project

Classifies airline tweets as **Negative / Neutral / Positive**.

- **Dataset:** Twitter US Airline Sentiment (CrowdFlower) - https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
- **Input column:** `text` | **Target column:** `airline_sentiment` | **Samples:** 14,640 | **Classes:** 3
- **Features:** TF-IDF (unigrams + bigrams)
- **Models compared:** Multinomial Naive Bayes, Logistic Regression, Linear SVM
- **Metrics:** Accuracy, Precision, Recall, F1 (macro), Confusion Matrix
- **Deployed app:** `<https://airline-sentiment-nj3zqgfegms73ce8fiyzcw.streamlit.app/>`
- **GitHub repository:** https://github.com/Manisha-263/airline-sentiment

## Project structure
```
airline-sentiment/
├── data/Tweets.csv            # dataset (download from Kaggle)
├── notebook.ipynb             # full pipeline: EDA -> cleaning -> TF-IDF -> models -> evaluation -> save
├── preprocess.py              # text cleaning, shared by notebook and app
├── app.py                     # Streamlit web application
├── model/                     # sentiment_model.joblib, tfidf_vectorizer.joblib, metrics.json (created by notebook)
├── results/                   # confusion matrices, comparison chart/table (created by notebook)
├── requirements.txt
└── README.md
```

## Run locally
```bash
pip install -r requirements.txt
pip install jupyter matplotlib seaborn        # only needed for the notebook
# 1. put Tweets.csv inside data/
# 2. run every cell of notebook.ipynb  (creates model/ and results/)
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Run the notebook first, then push **everything** (including `model/` and `requirements.txt`) to a public GitHub repo.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Select your repo, branch `main`, main file `app.py`, then **Deploy**.
4. Under **Advanced settings**, pick the same Python version you trained with (check `python --version`), so the pinned `scikit-learn` installs cleanly.
5. Copy the generated `https://....streamlit.app` link into this README and your submission.

## Results
Test set: 2,877 tweets (20% stratified split of 14,382 cleaned tweets).

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Multinomial Naive Bayes | 74.52% | 0.787 | 0.560 | 0.605 |
| Logistic Regression | 78.87% | 0.727 | 0.751 | 0.737 |
| Linear SVM (best) | 80.26% | 0.751 | 0.734 | 0.742 |

**Best model: Linear SVM** (highest macro F1, which is the fair metric because the classes are imbalanced: ~63% negative, ~21% neutral, ~16% positive).
Confusion matrices and charts are in `results/`.

**Data cleaning:** 14,640 raw tweets -> 14,382 after removing tweets with conflicting labels, exact duplicates, and tweets that were empty after cleaning.

**Limitations:** the neutral class is the hardest to classify; the model does not understand sarcasm and was trained only on airline tweets.
