import streamlit as st
from PIL import Image
import os
 
from imagecaption import generate_caption
from inference import load_model_and_tools, predict
from Database import save_result
 
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)

@st.cache_resource
def load_caption_model():

    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    return processor, model

@st.cache_resource
def load_toxic_model():
    return load_model_and_tools()

st.title("Toxic Content Classification System")
 
caption_processor, caption_model = load_caption_model()
 
toxic_model, tokenizer, encoder = load_toxic_model()

# ---------------- TEXT ---------------- #

text_input = st.text_area(
    "Enter Text"
)

if st.button("Classify Text"):

    prediction = predict(text_input,
                        toxic_model,
                        tokenizer,
                        encoder
                    )

    st.write("Prediction:", prediction)

    save_result(
        text_input,
        None,
        prediction
    )


# ---------------- IMAGE ---------------- #

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:

    image_path = os.path.join(
        "uploads",
        uploaded_file.name
    )

    with open(image_path, "wb") as f:

        f.write(uploaded_file.getbuffer())

    image = Image.open(image_path)

    st.image(image)

    if st.button("Generate Caption & Classify"):

        caption = generate_caption(
        image_path,
        caption_processor,
        caption_model
    )

        prediction = predict(caption,
                            toxic_model,
                            tokenizer,
                            encoder
                        )

        st.write("Caption:", caption)

        st.write("Prediction:", prediction)

        save_result(
            None,
            caption,
            prediction
        )