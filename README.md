# AI-Powered Sentiment Analysis Dashboard

A web application that classifies reviews and social-media text as **positive**, **negative** or **neutral** in real time.

## Features
- Real-time sentiment prediction through a web interface
- NLP preprocessing: tokenisation, stop-word removal (keeping negations like "not"), TF-IDF
- Multinomial Naive Bayes classifier
- Dashboard charts (class distribution and confusion matrix) built with Matplotlib

## Tech Stack
Python, Flask, NLTK, Scikit-learn, Pandas, Matplotlib, HTML, CSS, JavaScript

## Dataset
[Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) from Kaggle (~14,600 tweets). Download `Tweets.csv` and place it in the `data/` folder.

## Results
| Model | Dataset | Classes | Test accuracy |
|---|---|---|---|
| TF-IDF + Naive Bayes | IMDB 50K movie reviews | positive / negative | **89.06%** |
| TF-IDF + Complement Naive Bayes | Twitter US Airline Sentiment | positive / neutral / negative | **78.34%** |

Both use an 80/20 train-test split.

## How to Run
git clone https://github.com/prableenkaur2207/sentiment-dashboard.git
cd sentiment-dashboard
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/train.py
python src/charts.py
python app.py
```
Then open http://127.0.0.1:5000

## Project Structure
```
data/        dataset (not included)
models/      trained model and vectorizer
src/         preprocess.py, train.py, charts.py
static/      CSS, JavaScript, chart images
templates/   index.html
app.py       Flask server
```

## Author
Prableen Kaur