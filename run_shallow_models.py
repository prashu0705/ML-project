
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
import re
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
import shap
import matplotlib.pyplot as plt

# --- 1. DATA PREPROCESSING ---
print("Starting Data Preprocessing...")
# Download necessary NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Load the dataset
df = pd.read_csv('Fake-Job-Posting-Prediction/data/fake_job_postings.csv')

# Handle missing values
df.dropna(subset=['description'], inplace=True)
for col in ['location', 'department', 'salary_range', 'company_profile', 'requirements', 'benefits', 'employment_type', 'required_experience', 'required_education', 'industry', 'function']:
    df[col].fillna('not specified', inplace=True)

# Combine text columns
df['text'] = df['title'].fillna('') + ' ' + df['location'] + ' ' + df['department'] + ' ' + df['company_profile'] + ' ' + df['description'] + ' ' + df['requirements'] + ' ' + df['benefits'] + ' ' + df['employment_type'] + ' ' + df['required_experience'] + ' ' + df['required_education'] + ' ' + df['industry'] + ' ' + df['function']

# Preprocess text
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

df['processed_text'] = df['text'].apply(preprocess_text)
print("Data Preprocessing Complete.")

# --- 2. TF-IDF FEATURE EXTRACTION ---
print("Starting TF-IDF Feature Extraction...")
tfidf_vectorizer = TfidfVectorizer(max_features=5000)
X_tfidf = tfidf_vectorizer.fit_transform(df['processed_text'])
y = df['fraudulent']
X_train_tfidf, X_test_tfidf, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42, stratify=y)
print("TF-IDF Feature Extraction Complete.")

# --- 3. MODEL TRAINING AND EVALUATION ---
print("Starting Model Training and Evaluation...")

# Naive Bayes
print("\n--- Naive Bayes ---")
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)
y_pred_nb = nb_model.predict(X_test_tfidf)
print(classification_report(y_test, y_pred_nb))

# Logistic Regression
print("\n--- Logistic Regression ---")
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train_tfidf, y_train)
y_pred_lr = lr_model.predict(X_test_tfidf)
print(classification_report(y_test, y_pred_lr))

# SVM
print("\n--- SVM ---")
svm_model = SVC(random_state=42)
svm_model.fit(X_train_tfidf, y_train)
y_pred_svm = svm_model.predict(X_test_tfidf)
print(classification_report(y_test, y_pred_svm))

# Random Forest
print("\n--- Random Forest ---")
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_tfidf, y_train)
y_pred_rf = rf_model.predict(X_test_tfidf)
print(classification_report(y_test, y_pred_rf))

# XGBoost
print("\n--- XGBoost ---")
xgb_model = XGBClassifier(random_state=42)
xgb_model.fit(X_train_tfidf, y_train)
y_pred_xgb = xgb_model.predict(X_test_tfidf)
print(classification_report(y_test, y_pred_xgb))

# --- 4. SHAP ANALYSIS ---
print("\n--- SHAP Analysis ---")
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test_tfidf)
shap.summary_plot(shap_values, X_test_tfidf, feature_names=tfidf_vectorizer.get_feature_names_out(), show=False)
plt.savefig('shap_summary_plot.png')
print("SHAP summary plot saved to shap_summary_plot.png")

print("\nShallow models script complete.")
