# Script for testing OWL-ViT
# transformer model
# according to tutorial
# with mosquito image
# https://towardsdatascience.com/object-detection-with-vision-transformer-for-open-world-localization-owl-vit-cb1ab6d4d7a9


import requests
from PIL import Image, ImageDraw, ImageFont
import torch
from transformers import OwlViTProcessor, OwlViTForObjectDetection
import matplotlib.pyplot as plt
from matplotlib import font_manager

# pip install transformers

processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
#http://webserver.mosquitoalert.com/media/tigapics/f8b7575c-f497-450f-bd93-9c329b1d85e4.jpg
url = "http://webserver.mosquitoalert.com/media/tigapics/f8b7575c-f497-450f-bd93-9c329b1d85e4.jpg"
image = Image.open(requests.get(url, stream=True).raw)

# test on queries containing "spider" word 
# texts = [["a photo of a mosquito", "a photo of a spider"]]
texts = [["a photo of a mosquito", "a photo of a insect"]]
# texts = [["a photo of a spider", "a photo of a insect"]]
inputs = processor(text=texts, images=image, return_tensors="pt")
outputs = model(**inputs)

# target image sizes (height, width) to rescale box predictions [batch_size, 2]
target_sizes = torch.Tensor([image.size[::-1]])
# Convert outputs (bounding boxes and class logits) to COCO API
results = processor.post_process(outputs=outputs, target_sizes=target_sizes)

i = 0 # Retrieve predictions for the first image for the corresponding text queries
text = texts[i]
boxes, scores, labels = results[i]["boxes"], results[i]["scores"], results[i]["labels"]

score_threshold = 0.1
for box, score, label in zip(boxes, scores, labels):
    box = [round(i, 2) for i in box.tolist()]
    if score >= score_threshold:
        print(f"Detected {text[label]} with confidence {round(score.item(), 3)} at location {box}")

# Printing bounding boxes

# Load a larger font for text
font = font_manager.FontProperties(family='sans-serif', weight='bold')
# font = ImageFont.truetype('./.AI/lib/python3.10/site-packages/cv2/qt/fonts/DejaVuSans.ttf', 10)
file = font_manager.findfont(font)
# print(file)
font = ImageFont.truetype(file, 60)

# Open the image and create a drawing context
image = Image.open(requests.get(url, stream=True).raw)
draw = ImageDraw.Draw(image)

# Define a function to draw a bounding box with probability
def draw_box(draw, box, score, label, font):
    box = [int(i) for i in box.tolist()]
    draw.rectangle(box, outline="red", width=3)
    draw.text((box[0], box[1] - 20), f"{text[label]}: {round(score.item(), 3)}", fill="red", font=font)

# Iterate through the detected objects and draw bounding boxes with probabilities
for box, score, label in zip(boxes, scores, labels):
    if score >= score_threshold:
        draw_box(draw, box, score, label, font)

# Display the image
image.show()