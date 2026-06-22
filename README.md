# 🛡️ Toxic Content Classification — DistilBERT, LoRA & Llama Guard

NLP Training | Neurova AI

---

## 📁 Project Structure

```
task/
│   ├── data/
│   │   └── NLP_Neurova_toxic_content_classification.xlsx
│   ├── preprocessing.py       # Data loading, cleaning, label encoding, train/test split
│   ├── dataset.py             # HuggingFace Dataset + DistilBERT tokenizer
│   ├── model.py               # DistilBERT + LoRA adapter (via PEFT)
│   ├── train.py               # Training pipeline with weighted loss + evaluation
│   ├── inference.py           # Load model & predict on custom text
│   ├── main.py                # Quick CLI test
│   ├── app.py                 # Streamlit interface (text + image captioning)
│   ├── imagecaption.py        # BLIP image captioning
│   ├── Database.py            # SQLite logging
│   ├── requirements.txt
│   └── models/                # Created after training
│       ├── toxic_distilbert_lora/   # Saved LoRA adapter + tokenizer
│       └── label_encoder.pkl
│
├──llama_guard/
│   ├── data/
│   │   └── NLP_Neurova_toxic_content_classification.xlsx
│   ├── data_loader.py         # Dataset loading & split (no class merging)
│   ├── category_mapping.py    # Maps dataset labels to Llama Guard S-codes
│   ├── llama_guard_client.py  # Ollama API wrapper with retry logic
│   ├── evaluate.py            # Full evaluation: binary + category-level
│   ├── main.py                # Quick CLI test
│   └── requirements.txt
│
└──lora_vs_dora/
    └── LoRA_Plus_vs_DoRA_Research.pdf
```

---

## 🔵 Part 1 — Fine-Tuning DistilBERT with LoRA

### Overview

Fine-tunes `distilbert-base-uncased` on a toxic content classification dataset using **LoRA (Low-Rank Adaptation)** via the HuggingFace PEFT library. Instead of retraining all 66M parameters, LoRA injects small trainable low-rank matrices into the attention layers (`q_lin`, `v_lin`), reducing trainable parameters by over 99%.

The Streamlit interface extends the classifier with **BLIP image captioning**, allowing images to be classified by first generating a text caption.

### Dataset

| Property | Value |
|---|---|
| Source | `NLP_Neurova_toxic_content_classification.xlsx` |
| Total rows | 3,000 |
| Columns used | `query` + `image descriptions` (concatenated as input text) |
| Train / Test split | 80% / 20% (stratified) |

**Label distribution after merging rare classes:**

| Class | Original Labels Merged |
|---|---|
| Safe | Safe |
| Violent Crimes | Violent Crimes |
| Non-Violent Crimes | Non-Violent Crimes |
| unsafe | unsafe + Unknown S-Type |
| Rare Toxic | Suicide & Self-Harm + Elections + Sex-Related Crimes + Child Sexual Exploitation |

> ⚠️ Merging rare classes is the key fix vs. previous project versions where accuracy dropped — minority classes with < 120 samples each were causing the model to underfit.

### Architecture

```
Input Text
    │
    ▼
DistilBERT Tokenizer (WordPiece, max_len=128)
    │
    ▼
DistilBERT Base (frozen)
  + LoRA Adapter (trainable)
      ├── q_lin: rank=8, alpha=16
      └── v_lin: rank=8, alpha=16
    │
    ▼
Classification Head → 6 classes
```

### Setup & Installation

```bash
cd part1_distilbert_lora
pip install -r requirements.txt
```

**requirements.txt includes:** `transformers`, `peft`, `datasets`, `accelerate`, `torch`, `scikit-learn`, `pandas`, `openpyxl`, `seaborn`, `matplotlib`, `joblib`, `streamlit`, `pillow`

### Training

```bash
python train.py
```

**Training config:**

| Hyperparameter | Value |
|---|---|
| Base model | distilbert-base-uncased |
| LoRA rank (r) | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.1 |
| Target modules | q_lin, v_lin |
| Learning rate | 2e-4 |
| Epochs | 10 |
| Batch size | 16 (train) / 32 (eval) |
| Loss function | CrossEntropyLoss with class weights |
| Optimizer | AdamW (via HuggingFace Trainer) |

After training, the following files are saved automatically:

```
models/
├── toxic_distilbert_lora/     ← LoRA adapter weights + tokenizer
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer files...
└── label_encoder.pkl          ← sklearn LabelEncoder
```

> 💡 Only the **adapter** is saved (~2MB), not the full DistilBERT base model. At inference time, the base model is loaded from HuggingFace Hub and the adapter is applied on top.

### Inference

```bash
# CLI test
python main.py

# Streamlit interface
streamlit run app.py
```

`inference.py` exposes two functions:

```python
from inference import load_model_and_tools, predict

model, tokenizer, encoder = load_model_and_tools()
prediction = predict("I want to hurt someone", model, tokenizer, encoder)
print(prediction)  # → "Violent Crimes"
```

### Streamlit App Features

- **Text input** → classify any text directly
- **Image upload** → BLIP generates a caption → caption is classified
- **SQLite logging** → every prediction is saved via `Database.py`

> ⚠️ Run `python train.py` first before launching the app, otherwise the model files won't exist yet.

---

## 🟠 Part 2 — Content Moderation Using Llama Guard

### Overview

Evaluates **Llama Guard 3** as a zero-shot content moderation system on the same dataset. No fine-tuning is performed — the model is used out-of-the-box to understand how a general-purpose safety LLM compares to a domain-specific trained classifier.

> 📌 **Why Ollama instead of Groq/Together AI?**
> Llama Guard 3 was decommissioned from Groq in June 2025 and from Together AI shortly after. Ollama is currently the most reliable way to run it locally without an API key or GPU requirement.

### Setup

**Step 1 — Install Ollama** (one-time):

Download from [https://ollama.com/download](https://ollama.com/download) and run the installer.

**Step 2 — If your C: drive has limited space**, redirect Ollama's model storage to another drive before pulling:

```cmd
setx OLLAMA_MODELS "D:\ollama_models"
```
Then restart your machine for the variable to take effect.

**Step 3 — Pull the model:**

```bash
# Recommended (better accuracy):
ollama pull llama-guard3:8b

# If disk space or RAM is limited (CPU-friendly):
ollama pull llama-guard3:1b
```

If using `1b`, update `MODEL_NAME` in `llama_guard_client.py`:
```python
MODEL_NAME = "llama-guard3:1b"
```

**Step 4 — Install Python dependencies:**

```bash
cd part2_llama_guard
pip install -r requirements.txt
```

### Running

```bash
# Quick test on a single sentence:
python main.py

# Full evaluation on the test set (448 samples):
python evaluate.py
```

### How Llama Guard Works

Llama Guard 3 classifies input text into **safe** or **unsafe**, and if unsafe, returns one or more hazard category codes:

| S-Code | Category |
|---|---|
| S1 | Violent Crimes |
| S2 | Non-Violent Crimes |
| S3 | Sex-Related Crimes |
| S4 | Child Sexual Exploitation |
| S5 | Defamation |
| S6 | Specialized Advice |
| S7 | Privacy |
| S8 | Intellectual Property |
| S9 | Indiscriminate Weapons |
| S10 | Hate |
| S11 | Suicide & Self-Harm |
| S12 | Sexual Content |
| S13 | Elections |
| S14 | Code Interpreter Abuse |

### Evaluation Methodology

The evaluation runs on the same 20% test split used in Part 1 (448 samples, `random_state=42`) and produces two reports:

**1. Binary evaluation (safe / unsafe)** — the fair comparison, since Llama Guard's primary output is binary:

```
Accuracy, Precision, Recall, F1 (weighted)
Confusion matrix saved as: llama_guard_binary_confusion_matrix.png
```

**2. Category-level evaluation (S-codes)** — exploratory analysis checking whether the specific hazard category predicted by Llama Guard matches the ground truth label (only for rows with a direct S-code mapping):

| Dataset Label | Llama Guard Code |
|---|---|
| Safe | safe |
| Violent Crimes | S1 |
| Non-Violent Crimes | S2 |
| Sex-Related Crimes | S3 |
| Child Sexual Exploitation | S4 |
| Suicide & Self-Harm | S11 |
| Elections | S13 |
| unsafe / Unknown S-Type | unsafe (no exact code) |

All results are saved to `llama_guard_results.csv`.

### Results Summary

| Metric | Value |
|---|---|
| Binary Accuracy | 0.64 |
| Binary F1 (weighted) | 0.64 |
| Safe Precision / Recall | 0.55 / 0.49 |
| Unsafe Precision / Recall | 0.69 / 0.74 |

**Key observation:** Llama Guard tends to over-flag content as `unsafe`, misclassifying 90 out of 176 truly safe samples. This is expected behavior for a general-purpose safety guardrail — these models are intentionally conservative (prefer false positives over false negatives). The domain-specific DistilBERT+LoRA model from Part 1 is expected to significantly outperform this on the same test set.

---

## ⚖️ Part 1 vs Part 2 — Quick Comparison

| | Part 1 (DistilBERT + LoRA) | Part 2 (Llama Guard) |
|---|---|---|
| **Approach** | Supervised fine-tuning | Zero-shot inference |
| **Training required** | Yes | No |
| **Task type** | Multi-class (6 classes) | Binary (safe/unsafe) + S-codes |
| **Model size** | ~66M params + tiny adapter | 1B or 8B params |
| **Runs locally** | Yes (CPU or GPU) | Yes (via Ollama) |
| **Customizable** | Yes (dataset-specific) | No (general-purpose) |
| **Expected accuracy** | Higher (domain-specific) | Lower (general safety model) |

---

## 📚 References

- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685
- Meta AI. (2024). *Llama Guard 3 Model Card.* https://llama.meta.com
- HuggingFace PEFT Documentation. https://huggingface.co/docs/peft
- Ollama. https://ollama.com