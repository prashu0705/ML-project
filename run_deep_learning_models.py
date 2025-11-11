
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
import re
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Embedding, Bidirectional, LSTM
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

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


# MLP
print("\n--- MLP ---")
X_train_dense, X_test_dense = X_train_tfidf.toarray(), X_test_tfidf.toarray()
mlp_model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_dense.shape[1],)),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])
mlp_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
mlp_model.fit(X_train_dense, y_train, epochs=5, batch_size=32, validation_split=0.1, verbose=0)
y_pred_mlp_prob = mlp_model.predict(X_test_dense)
y_pred_mlp = (y_pred_mlp_prob > 0.5).astype(int)
print(classification_report(y_test, y_pred_mlp))

# BiLSTM
print("\n--- BiLSTM ---")
tokenizer_lstm = Tokenizer(num_words=10000)
tokenizer_lstm.fit_on_texts(df['processed_text'])
sequences = tokenizer_lstm.texts_to_sequences(df['processed_text'])
X_seq = pad_sequences(sequences, maxlen=200)
X_train_seq, X_test_seq, y_train_seq, y_test_seq = train_test_split(X_seq, y, test_size=0.2, random_state=42, stratify=y)
bilstm_model = Sequential([
    Embedding(10000, 128, input_length=X_train_seq.shape[1]),
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.5),
    Bidirectional(LSTM(32)),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])
bilstm_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
bilstm_model.fit(X_train_seq, y_train_seq, epochs=2, batch_size=32, validation_split=0.1, verbose=0)
y_pred_bilstm_prob = bilstm_model.predict(X_test_seq)
y_pred_bilstm = (y_pred_bilstm_prob > 0.5).astype(int)
print(classification_report(y_test_seq, y_pred_bilstm))

print("\nDeep learning models script complete.")
