import pandas as pd
import re
from sklearn.model_selection import train_test_split

df = pd.read_excel("data/NLP_Neurova_toxic_content_classification.xlsx")
df = df.drop_duplicates(subset=['text'])
df = df.sample(frac=1).reset_index(drop=True)

if __name__ == "__main__":

    print(df["Toxic Category"].value_counts())


def preprocessing_text(text):
    text = str(text)
    text = text.lower()  
    text = re.sub(r"\s+"," ",text).strip()  # remove extra spaces
    text = re.sub(r'http\S+|www\S+', '', text) # remove urls
    text = re.sub(r'[^\w\s]', '', text)  # remove punctuation
    text = re.sub(r'\d+', '', text)  # remove numbers

    return text

df["text"] = df["text"].apply(preprocessing_text)

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["Toxic Category"],
    test_size=0.2,
    random_state=42,
    stratify=df["Toxic Category"],
)

if __name__ == "__main__":
    print(f"Test set size: {len(X_test)}")
    print(y_test.value_counts())