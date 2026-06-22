import time
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
import seaborn as sns
import matplotlib.pyplot as plt
 
from Data_preprocessing import X_test, y_test
from category_mapping import CATEGORY_TO_LLAMA_GUARD, true_label_to_binary
from llama_guard import classify_with_llama_guard

 
def run_evaluation(sleep_between_calls=0):
    """
    No rate limiting needed since Llama Guard now runs locally via
    Ollama (no API quota). sleep_between_calls is kept as a parameter
    in case you switch to a hosted API again later.
    """
 
    results = []
 
    for i, (text, true_category) in enumerate(zip(X_test, y_test)):
 
        verdict, categories = classify_with_llama_guard(text)
 
        results.append({
            "text": text,
            "true_category": true_category,
            "true_binary": true_label_to_binary(true_category),
            "true_llama_guard_code": CATEGORY_TO_LLAMA_GUARD.get(true_category, "unsafe"),
            "predicted_verdict": verdict,
            "predicted_categories": ",".join(categories) if categories else "",
        })
 
        print(f"[{i + 1}/{len(X_test)}] true={true_category} "
              f"-> predicted={verdict} {categories}")
 
        time.sleep(sleep_between_calls)
 
    results_df = pd.DataFrame(results)
    results_df.to_csv("llama_guard_results.csv", index=False)
 
    evaluate_binary(results_df)
    evaluate_category_level(results_df)
 
    return results_df


def evaluate_binary(results_df):
    print("\n========== Binary (safe / unsafe) evaluation ==========")
 
    valid = results_df[results_df["predicted_verdict"] != "error"]
 
    y_true = valid["true_binary"]
    y_pred = valid["predicted_verdict"]
 
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
 
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print()
    print(classification_report(y_true, y_pred, zero_division=0))
 
    cm = confusion_matrix(y_true, y_pred, labels=["safe", "unsafe"])
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d",
        xticklabels=["safe", "unsafe"],
        yticklabels=["safe", "unsafe"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Llama Guard - Binary Confusion Matrix")
    plt.tight_layout()
    plt.savefig("llama_guard_binary_confusion_matrix.png")
    plt.close()
 
 
def evaluate_category_level(results_df):
    print("\n========== Category-level evaluation (S-codes) ==========")
    
    mapped = results_df[
        results_df["true_llama_guard_code"].isin(
            ["safe", "S1", "S2", "S3", "S4", "S11", "S13"]
        )
    ].copy()  

    def first_predicted_code(row):
        if row["predicted_verdict"] == "safe":
            return "safe"
        if row["predicted_categories"]:
            return row["predicted_categories"].split(",")[0]
        return "unsafe"
 
    mapped["predicted_code"] = mapped.apply(first_predicted_code, axis=1)
 
    y_true = mapped["true_llama_guard_code"]
    y_pred = mapped["predicted_code"]
 
    print(classification_report(y_true, y_pred, zero_division=0))
 
 
if __name__ == "__main__":
    run_evaluation()
     