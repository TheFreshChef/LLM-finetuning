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

# 1) Load SST-2
raw = load_dataset("glue", "sst2")

# 2) Tokenizer & preprocessing
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
def preprocess(batch):
    return tokenizer(batch["sentence"], truncation=True, padding="max_length", max_length=128)
data = raw.map(preprocess, batched=True)

# 3) Rename & format for Trainer
data = data.rename_column("label", "labels")
data.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# 4) Load metric
metric = evaluate.load("accuracy")

# 5) Load model and freeze all except the classifier head
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased")
for name, param in model.named_parameters():
    if not name.startswith("classifier"):
        param.requires_grad = False

# 6) Training arguments (no evaluation_strategy here)
training_args = TrainingArguments(
    output_dir="out/baseline",
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    learning_rate=5e-4,
    num_train_epochs=2,
    logging_steps=100,
    save_total_limit=1,
    fp16=True,
)

# 7) compute_metrics callback
def compute_metrics(eval_pred):
    preds = eval_pred.predictions.argmax(-1)
    return metric.compute(predictions=preds, references=eval_pred.label_ids)

# 8) Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=data["train"],
    eval_dataset=data["validation"],
    compute_metrics=compute_metrics,
)

# 9) Train & time
start = time.time()
trainer.train()
baseline_time = time.time() - start
print(f"Baseline (feature-extraction) training time: {baseline_time:.1f}s")

# 10) Evaluate once at the end
res = trainer.evaluate()
baseline_acc = res["eval_accuracy"]
print(f"Baseline validation accuracy: {baseline_acc:.4f}")

# 11) Save head-only model
model.save_pretrained("checkpoints/baseline_feature_extraction")