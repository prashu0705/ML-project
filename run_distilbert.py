
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Load the processed data
df = pd.read_csv('Fake-Job-Posting-Prediction/data/fake_job_postings.csv')
# Handle missing values
df.dropna(subset=['description'], inplace=True)
for col in ['location', 'department', 'salary_range', 'company_profile', 'requirements', 'benefits', 'employment_type', 'required_experience', 'required_education', 'industry', 'function']:
    df[col].fillna('not specified', inplace=True)

# Combine text columns
df['text'] = df['title'].fillna('') + ' ' + df['location'] + ' ' + df['department'] + ' ' + df['company_profile'] + ' ' + df['description'] + ' ' + df['requirements'] + ' ' + df['benefits'] + ' ' + df['employment_type'] + ' ' + df['required_experience'] + ' ' + df['required_education'] + ' ' + df['industry'] + ' ' + df['function']


# DistilBERT
print("\n--- DistilBERT ---")
df_sample = df.sample(n=100, random_state=42)
print(f"Training DistilBERT on a sample of {len(df_sample)} rows.")
X_train_bert, X_test_bert, y_train_bert, y_test_bert = train_test_split(df_sample['text'], df_sample['fraudulent'], test_size=0.2, random_state=42, stratify=df_sample['fraudulent'])

tokenizer_bert = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
model_bert = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)

train_inputs = tokenizer_bert(X_train_bert.tolist(), padding=True, truncation=True, return_tensors="pt", max_length=512)
test_inputs = tokenizer_bert(X_test_bert.tolist(), padding=True, truncation=True, return_tensors="pt", max_length=512)
train_labels = torch.tensor(y_train_bert.tolist())
test_labels = torch.tensor(y_test_bert.tolist())

train_dataset = TensorDataset(train_inputs['input_ids'], train_inputs['attention_mask'], train_labels)
test_dataset = TensorDataset(test_inputs['input_ids'], test_inputs['attention_mask'], test_labels)
train_dataloader = DataLoader(train_dataset, batch_size=8)
test_dataloader = DataLoader(test_dataset, batch_size=8)

optimizer = AdamW(model_bert.parameters(), lr=5e-5)
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model_bert.to(device)

model_bert.train()
for epoch in range(1):
    for batch in train_dataloader:
        optimizer.zero_grad()
        input_ids, attention_mask, labels = [b.to(device) for b in batch]
        outputs = model_bert(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

model_bert.eval()
all_preds = []
with torch.no_grad():
    for batch in test_dataloader:
        input_ids, attention_mask, labels = [b.to(device) for b in batch]
        outputs = model_bert(input_ids, attention_mask=attention_mask)
        preds = torch.argmax(outputs.logits, dim=1)
        all_preds.extend(preds.cpu().numpy())

print(classification_report(y_test_bert.tolist(), all_preds))
