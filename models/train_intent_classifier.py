# models/train_intent_classifier.py
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/banking77_train.csv")  # text, label columns

le = LabelEncoder()
df['label_id'] = le.fit_transform(df['label'])

import pickle
with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

def tokenize(batch):
    return tokenizer(batch['text'], truncation=True, padding='max_length', max_length=128)

train_df = df.sample(frac=0.85, random_state=42)
val_df = df.drop(train_df.index)

train_ds = Dataset.from_pandas(train_df[['text','label_id']].rename(columns={'label_id':'label'}))
val_ds = Dataset.from_pandas(val_df[['text','label_id']].rename(columns={'label_id':'label'}))
train_ds = train_ds.map(tokenize, batched=True)
val_ds = val_ds.map(tokenize, batched=True)
train_ds.set_format('torch', columns=['input_ids','attention_mask','label'])
val_ds.set_format('torch', columns=['input_ids','attention_mask','label'])

model = RobertaForSequenceClassification.from_pretrained("roberta-base", num_labels=77)

args = TrainingArguments(
    output_dir="models/intent_classifier",
    num_train_epochs=5,
    per_device_train_batch_size=16,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
)

trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds)
trainer.train()
trainer.save_model("models/intent_classifier/final")
tokenizer.save_pretrained("models/intent_classifier/final")