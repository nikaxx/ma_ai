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
# image1 = imread("/home/monika/Documents/tempImages/astronaut.png")
# image = Image.fromarray(np.uint8(image)).convert("RGB")

#image.show()

# image2 = imread("/home/monika/Documents/tempImages/coffee.png")
#imshow(image2)
# plt.show()

# threshold to eliminate low probability predictions
score_thresholds = 0.1

# Text queries to search the image for
text_queries1 = ["mosquito", "insect"]
text_queries = [["mosquito", "insect"], ["mosquito", "insect"]]

# Use GPU if available
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"device: {device}") 
# Print response: "device: cpu"

# first image of a mosquito
image3 = imread("/home/monika/challenge_23_v1/images/0140ec35-65d8-4906-a111-8084bc3d2060.jpeg")
# image3 = imread("/home/monika/datasets_not_sync/datasets_for_manipulations/challenge_phase1_owl_vit_testing/public_train10/images/0000c8c4-e87a-44b8-84d4-8bebcf75645c.jpeg")
# image3 = Image.fromarray(np.uint8(image3)).convert("RGB")
# image3.show()

# second image of a mosquito
image4 = imread("/home/monika/challenge_23_v1/images/019d3740-481b-4198-80d1-a668dcb4df4f.jpeg")
#image4 = imread("/home/monika/datasets_not_sync/datasets_for_manipulations/challenge_phase1_owl_vit_testing/public_train10/images/000266e4-6032-4bc2-a063-2a544faa97d5.jpeg")
# image4 = Image.fromarray(np.uint8(image4)).convert("RGB")
# image4.show()

# prepare batch of images
images = [image3, image4]
images = [Image.fromarray(np.uint8(img)).convert("RGB") for img in images]

# Process image and text inputs
inputs = processor(text=text_queries, images=images, return_tensors="pt").to(device)

# Print input names and shapes
for key, val in inputs.items():
    print(f"{key}: {val.shape}")

# Get predictions
with torch.no_grad():
    outputs = model(**inputs)

for k, val in outputs.items():
    if k not in {"text_model_output", "vision_model_output"}:
        print(f"{k}: shape of {val.shape}")

print("\nText model outputs")
for k, val in outputs.text_model_output.items():
    print(f"{k}: shape of {val.shape}")

print("\nVision model outputs")
for k, val in outputs.vision_model_output.items():
    print(f"{k}: shape of {val.shape}")

# Lets plot the predictions for the images

# Threshold to eliminate low probability predictions
score_threshold = 0.1

mixin = ImageFeatureExtractionMixin()

# We printed the output predictions on the resized input image
# OWL-ViT outputs normalized box coordinates in [cx, cy, w, h]
# format assuming a fixed input image size

# Loop over images
for i in range(len(images)):
    image_idx = i
    image_size = model.config.vision_config.image_size
    image = mixin.resize(images[image_idx], image_size)
    input_image = np.asarray(image).astype(np.float32) / 255.0

    # Get prediction logits
    logits = torch.max(outputs["logits"][image_idx], dim=-1)
    scores = torch.sigmoid(logits.values).cpu().detach().numpy()

    # Get prediction labels and boundary boxes
    labels = logits.indices.cpu().detach().numpy()
    boxes = outputs["pred_boxes"][image_idx].cpu().detach().numpy()

    plot_predictions(input_image, text_queries1, scores, boxes, labels)
    plt.show()

# Post-processing model predictions
# OWLVitProcessor post_process() method convert the model outputs to a COCO API format 
# and retrieve rescaled coordinates (with respect to the original image sizes)
# in [x0, y0, x1, y1] format

# Target image sizes (height, width) to rescale box predictions [batch_size, 2]
target_sizes = torch.Tensor([img.size[::-1] for img in images]).to(device)

# Convert outputs (bounding boxes and class logits) to COCO API
results = processor.post_process(outputs=outputs, target_sizes= target_sizes)

# Loop over predictions for each image in the batch
for i in range(len(images)):
    print(f"\nProcessing image {i}")
    text = text_queries[i]
    boxes, scores, labels = results[i]["boxes"], results[i]["scores"], results[i]["labels"]

    for box, score, label in zip(boxes, scores, labels):
        box = [round(i, 2) for i in box.tolist()]

        if score >= score_threshold:
            print(f"Detected {text[label]} with confidence {round(score.item(), 3)} at location {box}")
