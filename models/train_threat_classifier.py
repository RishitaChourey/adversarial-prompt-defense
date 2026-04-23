# models/train_threat_classifier.py
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import pandas as pd
import torch

df = pd.read_csv("../data/adversarial_augmented.csv")
df = df[['text', 'is_adversarial']].rename(columns={'is_adversarial': 'label'})
df['label'] = df['label'].astype(int)

train_df = df.sample(frac=0.85, random_state=42)
val_df = df.drop(train_df.index)

tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

def tokenize(batch):
    return tokenizer(batch['text'], truncation=True, padding='max_length', max_length=128)

train_ds = Dataset.from_pandas(train_df).map(tokenize, batched=True)
val_ds = Dataset.from_pandas(val_df).map(tokenize, batched=True)
train_ds.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
val_ds.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])

model = RobertaForSequenceClassification.from_pretrained("roberta-base", num_labels=2)

args = TrainingArguments(
    output_dir="./threat_classifier",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    warmup_steps=100,
    weight_decay=0.01,
    logging_dir="logs",
)

trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds)
trainer.train()
trainer.save_model("./threat_classifier/final")
tokenizer.save_pretrained("./threat_classifier/final")
print("Threat classifier saved.")