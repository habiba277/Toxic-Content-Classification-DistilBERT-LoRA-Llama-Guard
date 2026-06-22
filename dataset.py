from datasets import Dataset
from transformers import AutoTokenizer
from preprocessing import X_train, X_test, y_train, y_test

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def build_dataset(texts, labels):
    data = Dataset.from_dict({
        "text": list(texts),
        "label": list(labels),
    })

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
        )

    data = data.map(tokenize_fn, batched=True)
    data = data.remove_columns(["text"])
    data.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"],
    )

    return data


train_dataset = build_dataset(X_train, y_train)
test_dataset = build_dataset(X_test, y_test)

if __name__ == "__main__":
    print(train_dataset)
    print(test_dataset)
    print("Dataset prepared")
