import time
import torch
import evaluate
from transformers import DistilBertForSequenceClassification, Trainer, TrainingArguments
from peft import get_peft_model, LoraConfig, TaskType

# 1) Load your pre‐tokenized SST‐2 data
from prepare_data import data

# 2) Accuracy metric
metric = evaluate.load("accuracy")

# 3) Load the base DistilBERT
base_model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased")

# 4) Attach LoRA adapters
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=32,
    target_modules=["q_lin", "v_lin"],
    lora_dropout=0.1,
)
model = get_peft_model(base_model, lora_config)


model.get_base_model = lambda: model.base_model

# 5) Training arguments
training_args = TrainingArguments(
    output_dir="out/lora",
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    learning_rate=5e-4,
    num_train_epochs=2,
    logging_steps=100,
    save_total_limit=1,
    fp16=True,
)

# 6) compute_metrics callback
def compute_metrics(p):
    preds = p.predictions.argmax(-1)
    return metric.compute(predictions=preds, references=p.label_ids)

# 7) Build Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=data["train"],
    eval_dataset=data["validation"],
    compute_metrics=compute_metrics,
)

# 8) Train & time it
start = time.time()
trainer.train()
print("LoRA training time:", time.time() - start)

# 9) Evaluate & save
res = trainer.evaluate()
print("LoRA eval:", res)
model.save_pretrained("lora_checkpoints")