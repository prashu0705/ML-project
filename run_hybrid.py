
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import DistilBertTokenizer, DistilBertModel
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

# Load the processed data
df = pd.read_csv('Fake-Job-Posting-Prediction/data/fake_job_postings.csv')
# Handle missing values
df.dropna(subset=['description'], inplace=True)
for col in ['location', 'department', 'salary_range', 'company_profile', 'requirements', 'benefits', 'employment_type', 'required_experience', 'required_education', 'industry', 'function']:
    df[col].fillna('not specified', inplace=True)

# Combine text columns
df['text'] = df['title'].fillna('') + ' ' + df['location'] + ' ' + df['department'] + ' ' + df['company_profile'] + ' ' + df['description'] + ' ' + df['requirements'] + ' ' + df['benefits'] + ' ' + df['employment_type'] + ' ' + df['required_experience'] + ' ' + df['required_education'] + ' ' + df['industry'] + ' ' + df['function']


# Hybrid (DistilBERT + XGBoost)
print("\n--- Hybrid (DistilBERT + XGBoost) ---")
df_sample_hybrid = df.sample(n=1000, random_state=42)
tokenizer_hybrid = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
model_hybrid = DistilBertModel.from_pretrained('distilbert-base-uncased')
inputs_hybrid = tokenizer_hybrid(df_sample_hybrid['text'].tolist(), padding=True, truncation=True, return_tensors="pt", max_length=512)
dataset_hybrid = TensorDataset(inputs_hybrid['input_ids'], inputs_hybrid['attention_mask'])
dataloader_hybrid = DataLoader(dataset_hybrid, batch_size=8)
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model_hybrid.to(device)
model_hybrid.eval()
all_embeddings = []
with torch.no_grad():
    for batch in dataloader_hybrid:
        input_ids, attention_mask = [b.to(device) for b in batch]
        outputs = model_hybrid(input_ids, attention_mask=attention_mask)
        all_embeddings.append(outputs.last_hidden_state[:, 0, :].cpu().numpy())

X_embeddings = np.concatenate(all_embeddings, axis=0)
y_hybrid = df_sample_hybrid['fraudulent']
X_train_emb, X_test_emb, y_train_emb, y_test_emb = train_test_split(X_embeddings, y_hybrid, test_size=0.2, random_state=42, stratify=y_hybrid)
xgb_model_hybrid = XGBClassifier(random_state=42)
xgb_model_hybrid.fit(X_train_emb, y_train_emb)
y_pred_xgb_hybrid = xgb_model_hybrid.predict(X_test_emb)
print(classification_report(y_test_emb, y_pred_xgb_hybrid))
