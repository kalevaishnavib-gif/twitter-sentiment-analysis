import pandas as pd
import nltk
import re
import joblib

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# download stopwords (only first time)
nltk.download('stopwords')

# load dataset
data = pd.read_csv("dataset/twitter_data.csv")

# preprocessing
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

data['clean_tweet'] = data['tweet'].apply(clean_text)

# features & labels
X = data['clean_tweet']
y = data['sentiment']

# vectorization
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# model training
model = LogisticRegression()
model.fit(X_vectorized, y)

# save model
joblib.dump(model, "model/sentiment_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("Model trained and saved successfully!")