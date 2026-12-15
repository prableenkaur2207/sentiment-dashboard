import os

import matplotlib
matplotlib.use("Agg")  # lets Matplotlib draw without opening a window
import matplotlib.pyplot as plt
import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from preprocess import clean_text

os.makedirs("static/images", exist_ok=True)

df = pd.read_csv("data/Tweets.csv")[["text", "airline_sentiment"]].dropna()
df["clean"] = df["text"].apply(clean_text)
df = df[df["clean"].str.len() > 0]

# Chart 1: how many tweets of each sentiment
counts = df["airline_sentiment"].value_counts().reindex(["positive", "neutral", "negative"])
plt.figure(figsize=(6, 4))
plt.bar(counts.index, counts.values, color=["#16a34a", "#64748b", "#dc2626"])
plt.title("Dataset: Tweets per Sentiment")
plt.ylabel("Number of tweets")
plt.tight_layout()
plt.savefig("static/images/distribution.png", dpi=120)
plt.close()

# Chart 2: confusion matrix on the same test split used in training
_, X_test, _, y_test = train_test_split(
    df["clean"], df["airline_sentiment"],
    test_size=0.2, random_state=42, stratify=df["airline_sentiment"],
)
vectorizer = joblib.load("models/vectorizer.joblib")
model = joblib.load("models/model.joblib")
predictions = model.predict(vectorizer.transform(X_test))

labels = ["positive", "neutral", "negative"]
cm = confusion_matrix(y_test, predictions, labels=labels)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(range(3), labels)
plt.yticks(range(3), labels)
for i in range(3):
    for j in range(3):
        plt.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.colorbar()
plt.tight_layout()
plt.savefig("static/images/confusion_matrix.png", dpi=120)
plt.close()

print("Charts saved to static/images/")