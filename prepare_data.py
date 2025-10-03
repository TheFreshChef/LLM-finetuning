from datasets import load_dataset
from transformers import DistilBertTokenizerFast

# 1) Load SST-2 from GLUE
raw = load_dataset("glue", "sst2")

# 2) Tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

# 3) Preprocess function
def preprocess(batch):
    return tokenizer(batch["sentence"], truncation=True, padding="max_length", max_length=128)

# 4) Tokenize all splits
data = raw.map(preprocess, batched=True)

# 5) Rename label column & set format for Trainer
data = data.rename_column("label", "labels")
data.set_format("torch", columns=["input_ids", "attention_mask", "labels"])