# ==========================================
# Fake News Detection - Model Training
# Using Gemini API + Naive Bayes
# ==========================================

import os
from google import genai
import pandas as pd
import joblib
from dotenv import load_dotenv

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# Gemini API Configuration
# ==========================================
load_dotenv(dotenv_path=r"C:\Users\SAMSUNG\OneDrive\Desktop\fake news detection\.env")

API_KEY = os.getenv("GEMINI_API_KEY")
# print("API KEY:", API_KEY)
# if not API_KEY:
#     raise ValueError("Please set the GEMINI_API_KEY environment variable.")

client = genai.Client(api_key=API_KEY)

# ==========================================
# Change this to a model that exists in your account
# ==========================================

MODEL_NAME = "models/gemini-3.6-flash"

# ==========================================
# Function to Generate Headlines
# ==========================================

def generate_headlines(category, count):

  prompt = f"""
Generate exactly {count} unique news headlines.

Category: {category}

Requirements:
- Headlines should resemble real newspaper headlines.
- Use different topics: politics, sports, technology, health, business, education, entertainment, crime, international affairs, science.
- Do not repeat similar wording.
- Keep each headline between 8 and 18 words.
- No numbering.
- No bullets.
- Only headlines.
"""

response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

headlines = []

if response.text:
        for line in response.text.split("\n"):
            line = line.strip()
            if line:
                headlines.append(line)

return headlines[:count]


print("Generating Fake Headlines...")
fake_news = generate_headlines("Fake News", 1000)

print("Generating Real Headlines...")
real_news = generate_headlines("Real News", 1000)

print(len(fake_news), len(real_news))

fake_df = pd.DataFrame({
    "headline": fake_news,
    "label": 0
})

real_df = pd.DataFrame({
    "headline": real_news,
    "label": 1
})

data = pd.concat([fake_df, real_df], ignore_index=True)
data=data.drop_duplicates(subset="headline")
# shuffle the data
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

X = data["headline"]
y = data["label"]

vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True,
    max_features=5000,
    ngram_range=(1, 2))

X = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = MultinomialNB(alpha=0.5)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))

print(classification_report(y_test, pred))

joblib.dump(model, "fake_news_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model Saved Successfully")
