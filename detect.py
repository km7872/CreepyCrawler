from transformers import pipeline
from PIL import Image

classifier = pipeline("image-classification", model="microsoft/resnet-50")

image_path = "greenthing.png" 
image = Image.open(image_path)

result = classifier(image)[0]

print("Insect name:", result["label"])
