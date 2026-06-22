from inference import load_model_and_tools, predict

model, tokenizer, encoder = load_model_and_tools()

text = input("Enter text: ")

result = predict(text, model, tokenizer, encoder)

print("Prediction:", result)
