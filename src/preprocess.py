import re

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import TweetTokenizer

# Download the stop-word list (only downloads the first time)
nltk.download("stopwords", quiet=True)

# Tokeniser built for tweets: lowercases, removes @handles
_tokenizer = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)

# Stop-words, but we keep negation words because they change the meaning
_KEEP = {"no", "not", "nor", "never"}
_STOP_WORDS = set(stopwords.words("english")) - _KEEP


def clean_text(text):
    """Turn a raw tweet into a clean string of useful words."""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)                 # remove HTML tags
    text = text.replace("\u2019", "'")                   # curly apostrophe -> normal
    text = re.sub(r"http\S+|www\.\S+", "", text)         # remove links

    tokens = _tokenizer.tokenize(text)                   # split into words
    tokens = [t.lstrip("#") for t in tokens]             # "#flight" -> "flight"
    tokens = [t for t in tokens if re.fullmatch(r"[a-z']+", t) and len(t) > 1]

    kept = []
    for t in tokens:
        if t in _KEEP or t.endswith("n't") or t not in _STOP_WORDS:
            kept.append(t)

    return " ".join(kept)


if __name__ == "__main__":
    samples = [
        "@VirginAmerica plus you've added commercials to the experience... tacky.",
        "@united This is NOT good!!! Lost my bag again http://t.co/abc123 #fail",
        "@JetBlue Thanks so much, great service :)",
    ]
    for s in samples:
        print("BEFORE:", s)
        print("AFTER: ", clean_text(s))
        print()