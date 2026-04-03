from flask import Flask, render_template, request
from PIL import Image
import requests
import random
from transformers import BlipProcessor, BlipForConditionalGeneration

app = Flask(__name__)

# Load AI caption model
print("Loading AI model...")

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

print("Model loaded successfully!")


# Generate captions function
def generate_captions(image):

    inputs = processor(image, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_length=40,
        num_beams=5,
        num_return_sequences=3
    )

    captions = []

    for output in outputs:

        caption = processor.decode(output, skip_special_tokens=True)

        # Simulated confidence score
        confidence = round(random.uniform(85, 98), 2)

        captions.append({
            "text": caption,
            "confidence": confidence
        })

    return captions


@app.route("/", methods=["GET", "POST"])
def index():

    captions = []
    image_url = None

    if request.method == "POST":

        image_url = request.form.get("image_url")
        image_file = request.files.get("image_file")

        try:

            if image_url:

                img = Image.open(
                    requests.get(image_url, stream=True).raw
                ).convert("RGB")

                captions = generate_captions(img)

            elif image_file:

                img = Image.open(image_file).convert("RGB")

                captions = generate_captions(img)

        except Exception as e:

            print("Error:", e)

    return render_template(
        "index.html",
        captions=captions,
        image_url=image_url
    )


if __name__ == "__main__":

    app.run(debug=True)