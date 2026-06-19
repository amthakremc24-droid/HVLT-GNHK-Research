from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch

print("Loading processor...")
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")

print("Loading model...")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

print("Loading image...")
image = Image.open("wordsingle.jpeg").convert("RGB")

print("Processing image...")
pixel_values = processor(images=image, return_tensors="pt").pixel_values

print("Generating prediction...")
generated_ids = model.generate(pixel_values)

print("Decoding output...")
predicted_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("Predicted text:", predicted_text)