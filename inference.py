import torch
import joblib
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

BASE_MODEL = "distilbert-base-uncased"
ADAPTER_PATH = "models/toxic_distilbert_lora"

def load_model_and_tools():

    encoder = joblib.load("models/label_encoder.pkl")

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)

    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(encoder.classes_),
    )

    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()

    return model, tokenizer, encoder


def predict(text, model, tokenizer, encoder):

    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt",
    )

    with torch.no_grad():
        outputs = model(**inputs)

    pred = torch.argmax(outputs.logits, dim=1)

    return encoder.inverse_transform([pred.item()])[0]


if __name__ == "__main__":
    model, tokenizer, encoder = load_model_and_tools()

    sample_text = "I hate you and I want to hurt you"
    prediction = predict(sample_text, model, tokenizer, encoder)

    print(f"Text: {sample_text}")
    print(f"Predicted Toxic Category: {prediction}")
    