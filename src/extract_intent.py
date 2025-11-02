
import sys
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_DIR = "/content/drive/MyDrive/smart-assignment-planner/intent_lora"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR, local_files_only=True)

def predict_category(email_text: str):
    prompt = (
        "Classify this email into exactly ONE category:\n"
        "Categories: [Work, Personal, Report, Follow-up]\n\n"
        f"Email:\n{email_text}\n\nCategory:"
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=40)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

    for cat in ["Work", "Personal", "Report", "Follow-up"]:
        if cat.lower() in result.lower():
            return {"category": cat}

    return {"category": "Unknown", "raw": result}

if __name__ == "__main__":
    email_file = sys.argv[1]
    email_text = open(email_file).read()
    print(predict_category(email_text))
