import time
import torch
import evaluate
from datasets import load_dataset
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    Trainer,
    TrainingArguments,
)

# 1) Prepare data
raw = load_dataset("glue", "sst2")
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
def preprocess(batch):
    return tokenizer(batch["sentence"], truncation=True, padding="max_length", max_length=128)

data = raw.map(preprocess, batched=True)
data = data.rename_column("label", "labels")
data.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# 2) Load metric
metric = evaluate.load("accuracy")

# 3) Load model (all params trainable by default)
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased")

# 4) Training args
training_args = TrainingArguments(
    output_dir="out/full_ft",
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    learning_rate=5e-5,
    num_train_epochs=2,
    logging_steps=100,
    save_total_limit=1,
    fp16=True,
)

# 5) Compute-metrics callback
def compute_metrics(eval_pred):
    preds = eval_pred.predictions.argmax(-1)
    return metric.compute(predictions=preds, references=eval_pred.label_ids)

# 6) Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=data["train"],
    eval_dataset=data["validation"],
    compute_metrics=compute_metrics,
)

# 7) Train & time it
start = time.time()
trainer.train()
full_ft_time = time.time() - start
print(f"Full fine-tuning time: {full_ft_time:.1f}s")

# 8) Evaluate
res = trainer.evaluate()
full_ft_acc = res["eval_accuracy"]
print(f"Full fine-tuning val accuracy: {full_ft_acc:.4f}")

# 9) Save
model.save_pretrained("checkpoints/full_finetuned")