import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from preprocess import clean_text

df = pd.read_csv("data/IMDB Dataset.csv")[["review", "sentiment"]].dropna()
print("Rows loaded:", len(df))

print("Cleaning text (this takes 1-3 minutes)...")
df["clean"] = df["review"].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["sentiment"],
    test_size=0.2, random_state=42, stratify=df["sentiment"],
)

vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100000, sublinear_tf=True)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = MultinomialNB(alpha=0.5)
model.fit(X_train_tfidf, y_train)

predictions = model.predict(X_test_tfidf)
print("\nAccuracy: {:.2%}".format(accuracy_score(y_test, predictions)))
print(classification_report(y_test, predictions))

os.makedirs("models", exist_ok=True)
joblib.dump(vectorizer, "models/review_vectorizer.joblib")
joblib.dump(model, "models/review_model.joblib")
print("Saved review model.")