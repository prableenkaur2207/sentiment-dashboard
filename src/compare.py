import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB

from preprocess import clean_text

df = pd.read_csv("data/Tweets.csv")[["text", "airline_sentiment"]].dropna()
df["clean"] = df["text"].apply(clean_text)
df = df[df["clean"].str.len() > 0]

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["airline_sentiment"],
    test_size=0.2, random_state=42, stratify=df["airline_sentiment"],
)

results = []
for ngram in [(1, 1), (1, 2), (1, 3)]:
    for min_df in [1, 2, 3]:
        vec = TfidfVectorizer(ngram_range=ngram, min_df=min_df, sublinear_tf=True)
        Xtr = vec.fit_transform(X_train)
        Xte = vec.transform(X_test)
        for name, cls in [("MultinomialNB", MultinomialNB), ("ComplementNB", ComplementNB)]:
            for alpha in [0.05, 0.1, 0.3, 0.5, 1.0]:
                model = cls(alpha=alpha).fit(Xtr, y_train)
                acc = accuracy_score(y_test, model.predict(Xte))
                results.append((acc, name, ngram, min_df, alpha))

results.sort(reverse=True)
print("Top 8 combinations:")
for acc, name, ngram, min_df, alpha in results[:8]:
    print("{:.2%}  {}  ngram={}  min_df={}  alpha={}".format(acc, name, ngram, min_df, alpha))