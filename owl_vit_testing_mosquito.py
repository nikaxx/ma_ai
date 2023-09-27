#!pip install -q git+https://github.com/huggingface/transformers.git
# Install scikit-image
# pip install scikit-image
# Example of OWL-Vit inference accoring to 
# https://colab.research.google.com/github/huggingface/notebooks/blob/main/examples/zeroshot_object_detection_with_owlvit.ipynb#scrollTo=t7oKBoKQEz_w
# tutorial
# adjusted to work on mosquito data


# Set-up environment and imports
import cv2
import skimage
from skimage.io import imread, imshow
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import rcParams
import requests
from PIL import Image
from transformers import OwlViTProcessor, OwlViTForObjectDetection
from transformers.image_utils import ImageFeatureExtractionMixin

def plot_predictions(input_image, text_queries, scores, boxes, labels):
    fig, ax = plt.subplots(1, 1, figsize=(8,8))
    ax.imshow(input_image, extent=(0, 1, 1, 0))
    ax.set_axis_off()

    for score, box, label in zip(scores, boxes, labels):
        if score < score_thresholds:
            continue

        cx, cy, w, h = box
        ax.plot([cx-w/2, cx+w/2, cx+w/2, cx-w/2, cx-w/2],
        [cy-h/2, cy-h/2, cy+h/2, cy+h/2, cy-h/2], "r")
        ax.text(
        cx - w / 2,
        cy + h / 2 + 0.015,
        f"{text_queries[label]}: {score:1.2f}",
        ha="left",
        va="top",
        color="red",
        bbox={
        "facecolor": "white",
        "edgecolor": "red",
        "boxstyle": "square,pad=.3"
        })

# Load pretrained model and processor
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")

#Preprocess input image and text queries

# Download sample image
# image = imread("/home/monika/Documents/tempImages/astronaut.png")
# image = Image.fromarray(np.uint8(image)).convert("RGB")

#image.show()

# image2 = imread("/home/monika/Documents/tempImages/cat1.jpg")
#imshow(image2)
# plt.show()

# threshold to eliminate low probability predictions
score_thresholds = 0.1

# first image of mosquito
image3 = imread("/home/monika/challenge_23_v1/images/0140ec35-65d8-4906-a111-8084bc3d2060.jpeg")
image3 = Image.fromarray(np.uint8(image3)).convert("RGB")
image3.show()

# Text queries to search the image for

# test on queries containing "spider" word 
# text_queries = ["mosquito", "insect", "spider"]
text_queries = ["mosquito", "insect"]

# Use GPU if available
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"device: {device}") 
# Printed response: "device: cpu"

# Process image and text inputs
inputs = processor(text=text_queries, images=image3, return_tensors="pt").to(device)

# Print input names and shapes
for key, val in inputs.items():
    print(f"{key}: {val.shape}")

# Forward pass

# Set model in evaluation mode
model = model.to(device)
model.eval()

# Get predictions
with torch.no_grad():
    outputs = model(**inputs)

print(f"\n")
for k, val in outputs.items():
    if k not in {"text_model_output", "vision_model_output"}:
        print(f"{k}: shape of {val.shape}")

print("\nText model outputs")
for k, val in outputs.text_model_output.items():
    print(f"{k}: shape of {val.shape}")

print("\nVision model outputs")
for k, val in outputs.vision_model_output.items():
    print(f"{k}: shape of {val.shape}")

# Draw predictions on image
mixin = ImageFeatureExtractionMixin()

# Load example image
image_size = model.config.vision_config.image_size
image3 = mixin.resize(image3, image_size)
input_image = np.asarray(image3).astype(np.float32) / 255.0

# Get prediction logits
logits = torch.max(outputs["logits"][0], dim=-1)
scores = torch.sigmoid(logits.values).cpu().detach().numpy()

# Get prediction labels and boundary boxes
labels = logits.indices.cpu().detach().numpy()
boxes = outputs["pred_boxes"][0].cpu().detach().numpy()

plot_predictions(input_image, text_queries, scores, boxes, labels)
plt.show()

image4 = imread("/home/monika/challenge_23_v1/images/019d3740-481b-4198-80d1-a668dcb4df4f.jpeg")
image4 = Image.fromarray(np.uint8(image4)).convert("RGB")
image4.show()

# Process image and text inputs
inputs = processor(text=text_queries, images=image4, return_tensors="pt").to(device)

# Print input names and shapes
for key, val in inputs.items():
    print(f"{key}: {val.shape}")

# Forward pass

# Set model in evaluation mode
model = model.to(device)
model.eval()

# Get predictions
with torch.no_grad():
    outputs = model(**inputs)

print(f"\n")
for k, val in outputs.items():
    if k not in {"text_model_output", "vision_model_output"}:
        print(f"{k}: shape of {val.shape}")

print("\nText model outputs")
for k, val in outputs.text_model_output.items():
    print(f"{k}: shape of {val.shape}")

print("\nVision model outputs")
for k, val in outputs.vision_model_output.items():
    print(f"{k}: shape of {val.shape}")

# Load example image
image_size = model.config.vision_config.image_size
image4 = mixin.resize(image4, image_size)
input_image = np.asarray(image4).astype(np.float32) / 255.0

# Get prediction logits
logits = torch.max(outputs["logits"][0], dim=-1)
scores = torch.sigmoid(logits.values).cpu().detach().numpy()

# Get prediction labels and boundary boxes
labels = logits.indices.cpu().detach().numpy()
boxes = outputs["pred_boxes"][0].cpu().detach().numpy()

plot_predictions(input_image, text_queries, scores, boxes, labels)
plt.show()