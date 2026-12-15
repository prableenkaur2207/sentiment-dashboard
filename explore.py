import pandas as pd

df = pd.read_csv("data/Tweets.csv")
print(df.shape)
print(df[["airline_sentiment", "text"]].head())
print(df["airline_sentiment"].value_counts())