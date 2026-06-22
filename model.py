from transformers import AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType

MODEL_NAME = "distilbert-base-uncased"

def build_model(num_labels):

    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
    )
    # LoRA is injected into DistilBERT's attention projection layers
    # (q_lin / v_lin),small trainable low-rank matrices instead of updating the whole transformer.

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,   # the size of Low Rank matrix
        lora_alpha=16, # scaling factor for the low-rank matrix
        lora_dropout=0.1,
        target_modules=["q_lin", "v_lin"],
        bias="none",
    )

    model = get_peft_model(base_model, lora_config)

    return model

if __name__ == "__main__":
    model = build_model(num_labels=8)
    model.print_trainable_parameters()









