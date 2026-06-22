import os
import numpy as np
import torch
import torch.nn as nn
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from transformers import Trainer, TrainingArguments

from preprocessing import y_train, encoder
from dataset import train_dataset, test_dataset, tokenizer
from model import build_model

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train,
)
class_weights = torch.tensor(class_weights, dtype=torch.float)


# Custom Trainer: HuggingFace's Trainer does not support class
# weights out of the box, so we override compute_loss.
# **
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        loss_fct = nn.CrossEntropyLoss(
            weight=class_weights.to(logits.device)
        )
        loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

def train_model():

    num_labels = len(encoder.classes_)
    model = build_model(num_labels=num_labels)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir="checkpoints",
        num_train_epochs=10,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-4,          # LoRA can use a higher LR than full fine-tuning
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=20,
        report_to="none",
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Evaluation
    predictions = trainer.predict(test_dataset)
    preds = np.argmax(predictions.predictions, axis=-1)
    true_labels = predictions.label_ids

    print(classification_report(
        true_labels,
        preds,
        target_names=encoder.classes_,
    ))

    cm = confusion_matrix(true_labels, preds)
    plt.figure(figsize=(8, 8))
    sns.heatmap(
        cm, annot=True, fmt="d",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix - DistilBERT + LoRA")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png")
    plt.show()

    # Save the LoRA adapter only (not the full base model),
    # + the tokenizer and label encoder.    

    os.makedirs("models/toxic_distilbert_lora", exist_ok=True)

    model.save_pretrained("models/toxic_distilbert_lora")
    tokenizer.save_pretrained("models/toxic_distilbert_lora")

    joblib.dump(encoder, "models/label_encoder.pkl")

    print("Everything saved successfully")


if __name__ == "__main__":
    train_model()

