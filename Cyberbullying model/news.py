import pandas as pd
import numpy as np
import re
import string
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Machine Learning Models
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Load the dataset
df = pd.read_csv("cleaned_project_dataset.csv")  # Update with correct file name

# Basic Preprocessing Function
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')

# Custom Manglish Stopwords (Update with more as needed)
manglish_stopwords = set(["ente", "ninte", "nth", "polum", "ille", "ith", "ithu", "ann", "ar", "ennu", "aanu"])

def clean_text(text):
    text = text.lower()  # Convert to lowercase
    text = re.sub(r'https?://\S+|www\.\S+', '', text)  # Remove URLs
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    text = re.sub(r'\d+', '', text)  # Remove numbers
    text = " ".join([word for word in text.split() if word not in manglish_stopwords])  # Remove stopwords
    return text

df["cleaned_tweets"] = df["Tweets"].astype(str).apply(clean_text)




# Splitting Data
X = df["cleaned_tweets"]
y = df["Labels"].map({"NOT": 0, "OFF": 1})  # Convert labels to binary (0 = NOT, 1 = OFF)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from gensim.models import FastText
from sklearn.preprocessing import StandardScaler

# Train FastText embeddings
sentences = [tweet.split() for tweet in df["cleaned_tweets"]]
fasttext_model = FastText(sentences, vector_size=100, window=5, min_count=1, workers=4)

# Convert tweets into vectors (average word embeddings)
def get_fasttext_vector(text):
    words = text.split()
    word_vectors = [fasttext_model.wv[word] for word in words if word in fasttext_model.wv]
    if len(word_vectors) == 0:
        return np.zeros(100)  # If no words found, return a zero vector
    return np.mean(word_vectors, axis=0)

X_vectorized = np.array([get_fasttext_vector(text) for text in df["cleaned_tweets"]])

# Standardize embeddings
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_vectorized)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)


# Define Models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}
from sklearn.ensemble import VotingClassifier

# Define base models
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
logreg = LogisticRegression(max_iter=500)
rf = RandomForestClassifier(n_estimators=200, random_state=42)

# Ensemble Model
ensemble = VotingClassifier(estimators=[
    ('xgb', xgb), 
    ('logreg', logreg), 
    ('rf', rf)
], voting='soft')

# Train ensemble model
ensemble.fit(X_train, y_train)

# Evaluate performance
y_pred = ensemble.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"🚀 Improved Accuracy: {accuracy:.4f}")
print(classification_report(y_test, y_pred))


