import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB

from preprocess import clean_text

# 1. Load the data
df = pd.read_csv("data/Tweets.csv")
df = df[["text", "airline_sentiment"]].dropna()
print("Rows loaded:", len(df))

# 2. Clean every tweet (takes a few seconds)
print("Cleaning text...")
df["clean"] = df["text"].apply(clean_text)
df = df[df["clean"].str.len() > 0]

# 3. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"],
    df["airline_sentiment"],
    test_size=0.2,
    random_state=42,
    stratify=df["airline_sentiment"],
)
print("Training rows:", len(X_train), "| Testing rows:", len(X_test))

# 4. TF-IDF: turn words into numbers
vectorizer = TfidfVectorizer(ngram_range=(1, 3), min_df=3, sublinear_tf=True)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
print("Number of features:", X_train_tfidf.shape[1])

# 5. Train Naive Bayes
model = ComplementNB(alpha=1.0)
model.fit(X_train_tfidf, y_train)

# 6. Test it
predictions = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, predictions)
print("\nAccuracy: {:.2%}".format(accuracy))
print("\nDetailed report:")
print(classification_report(y_test, predictions))
print("Confusion matrix (rows = real, columns = predicted):")
print(confusion_matrix(y_test, predictions, labels=["negative", "neutral", "positive"]))

# 7. Save the model and vectorizer
os.makedirs("models", exist_ok=True)
joblib.dump(vectorizer, "models/vectorizer.joblib")
joblib.dump(model, "models/model.joblib")
print("\nSaved model to the models folder.")