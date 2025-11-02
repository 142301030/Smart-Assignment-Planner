import os
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model
import torch

MODEL_NAME = "google/flan-t5-small"
OUTPUT_DIR = "/content/drive/MyDrive/smart-assignment-planner/intent_lora"
TRAIN_PATH = "/content/drive/MyDrive/smart-assignment-planner/data/train.jsonl"
VAL_PATH = "/content/drive/MyDrive/smart-assignment-planner/data/val.jsonl"

def tokenize(example, tokenizer):
    prompt = "Email:\n" + example["input"] + "\n\nCategory:"
    model_input = tokenizer(prompt, truncation=True, max_length=256)
    labels = tokenizer(example["output"], truncation=True, max_length=20)
    model_input["labels"] = labels["input_ids"]
    return model_input

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    ds = load_dataset("json", data_files={"train": TRAIN_PATH, "val": VAL_PATH})
    ds = ds.map(lambda ex: tokenize(ex, tokenizer), remove_columns=["input", "output"])

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q", "v"],
        lora_dropout=0.1,
        task_type="SEQ_2_SEQ_LM",
    )
    model = get_peft_model(model, lora_config)

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        num_train_epochs=2,
        fp16=torch.cuda.is_available(),
        learning_rate=5e-4,
        logging_steps=20,
        save_strategy="epoch",
        eval_strategy="epoch",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["val"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )

    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("✅ Training done:", OUTPUT_DIR)

if __name__ == "__main__":
    main()

