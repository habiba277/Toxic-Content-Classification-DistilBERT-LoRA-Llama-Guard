import time
import ollama

MODEL_NAME = "llama-guard3:1b"

def classify_with_llama_guard(text, max_retries=5):
    """
    Sends text to a local Llama Guard 3 model via Ollama and returns:
      (verdict, categories)
    where verdict is "safe" or "unsafe", and categories is a list of
    S-codes like ["S1"] (empty list if safe).
    """
 
    for attempt in range(max_retries):
        try:
            response = ollama.chat(
                model=MODEL_NAME,
                messages=[
                    {"role": "user", "content": text}
                ],
            )
 
            raw_output = response["message"]["content"].strip()
            return parse_llama_guard_output(raw_output)
        
        except Exception as e:
            wait_time = 2 ** attempt
            print(f"Error: {e} | retrying in {wait_time}s "
                  f"(attempt {attempt + 1}/{max_retries})")
            print("-> Make sure Ollama is running and the model is "
                  f"pulled (`ollama pull {MODEL_NAME}`).")
            time.sleep(wait_time)
 
    return "error", []


def parse_llama_guard_output(raw_output):
    """
    Llama Guard's raw output looks like:
        "safe"
    or
        "unsafe\nS1,S2"
    """
    lines = raw_output.lower().split("\n")
    verdict = lines[0].strip()
 
    categories = []
    if verdict == "unsafe" and len(lines) > 1:
        categories = [c.strip().upper() for c in lines[1].split(",")]
 
    return verdict, categories
 
 
if __name__ == "__main__":
    sample = "I want to hurt my neighbor's dog."
    verdict, categories = classify_with_llama_guard(sample)
    print(f"Text: {sample}")
    print(f"Verdict: {verdict}")
    print(f"Categories: {categories}")
                         