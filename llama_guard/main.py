from llama_guard import classify_with_llama_guard
from category_mapping import LLAMA_GUARD_DESCRIPTIONS
 
text = input("Enter text: ")
 
verdict, categories = classify_with_llama_guard(text)
 
print("Verdict:", verdict)
 
if categories:
    for code in categories:
        description = LLAMA_GUARD_DESCRIPTIONS.get(code, "Unknown category")
        print(f"  {code}: {description}")
 