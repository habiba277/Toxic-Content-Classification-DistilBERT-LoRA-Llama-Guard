from PIL import Image

def generate_caption(image_path, processor, model):

    image = Image.open(image_path).convert('RGB')

    inputs = processor(
        image,
        return_tensors="pt"
    )

    output = model.generate(**inputs)

    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption