import os
import pickle
import csv
import emoji
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

# PART 1: Load and Preprocess Data
train_file = r"C:\Users\LAKSHMY V\OneDrive\Desktop\main proj\new prgrm\ml-Hasoc-offensive-train.csv"

# Ensure the file exists at the given path
train = pd.read_csv(train_file, sep='\t', header=None, names=["labels", "text"], quoting=csv.QUOTE_NONE)

# Remove emojis
train['text'] = train['text'].apply(lambda x: emoji.demojize(x))

# Train-Test Split
train, val = train_test_split(train, test_size=0.1, random_state=42)

# PART 2: Feature Extraction (TF-IDF)
vectorizer = TfidfVectorizer(max_features=5000)
X_train = vectorizer.fit_transform(train['text'])
X_val = vectorizer.transform(val['text'])

y_train = train['labels']
y_val = val['labels']

# PART 3: Train SVM Model
svm_model = SVC(kernel='linear')
svm_model.fit(X_train, y_train)

# Save the model and vectorizer
with open("offensive_model.pkl", "wb") as model_file:
    pickle.dump(svm_model, model_file)

with open("vectorizer.pkl", "wb") as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print("✅ Model trained and saved!")
