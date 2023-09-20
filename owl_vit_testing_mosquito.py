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

# image of mosquito
image3 = imread("/home/monika/challenge_23_v1/images/019d3740-481b-4198-80d1-a668dcb4df4f.jpeg")
#image3 = imread("/home/monika/challenge_23_v1/images/0140ec35-65d8-4906-a111-8084bc3d2060.jpeg")
#image3 = Image.fromarray(np.uint8(image3)).convert("RGB")

# Text queries to search the image for
text_queries = ["mosquito", "insect"]

# image3.show()

# Use GPU if available
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"device: {device}") 
# Print response: "device: cpu"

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

# # threshold to eliminate low probability predictions
score_thresholds = 0.1

# Get prediction logits
logits = torch.max(outputs["logits"][0], dim=-1)
scores = torch.sigmoid(logits.values).cpu().detach().numpy()

# Get prediction labels and boundary boxes
labels = logits.indices.cpu().detach().numpy()
boxes = outputs["pred_boxes"][0].cpu().detach().numpy()

plot_predictions(input_image, text_queries, scores, boxes, labels)
plt.show()

# Batch processing
print("\nBatch processing")
# Download the coffee mug image
image4 = imread("/home/monika/challenge_23_v1/images/019d3740-481b-4198-80d1-a668dcb4df4f.jpeg")
#image4 = Image.fromarray(np.uint8(image4)).convert("RGB")

# image # works in notebook
#image4.show()

# Preprocessing
images = [image3, image4]
images = [Image.fromarray(np.uint8(img)).convert("RGB") for img in images]

# Nexted list of text queries to search each image for
text_queries = ["mosquito", "insect", "diptera", "fly"]

# Process image and text inputs
inputs = processor(text=text_queries, images=images, return_tensors="pt").to(device)

print(f"\n")
# Print input names and shapes
for key, val in inputs.items():
    print(f"{key}: {val.shape}")

#image.show()
#**Note:** Notice the size of the `input_ids `and `attention_mask` 
# is `[batch_size * num_max_text_queries, max_length]`. 
# Max_length is set to 16 for all OWL-ViT models.

# Get predictions
with torch.no_grad():
    outputs = model(**inputs)

print(f"\n")
for k, val in outputs.items():
    if k not in {"text_model_output", "vision_model_output"}:
        print(f"{k}: shape of {val.shape}")

print("\nText model output")
for k, val in outputs.text_model_output.items():
    print(f"{k}: shape of {val.shape}")

print("\nVision model outputs")
for k, val in outputs.vision_model_output.items():
    print(f"{k}: shape of {val.shape}")

# Let's plot the prediction for the batch of images
# Loop over predictions for each image in the batch 

# Threshold to eliminate low probability predictions
score_thresholds = 0.1

for i in range(len(images)):
    print(f"\nPloting predictions {i}")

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

    plot_predictions(input_image, text_queries, scores, boxes, labels)
    plt.show()

# Post-processing model predictions
# Notice how we printed the output predictions on 
# the resized input image. This is because OWL-ViT 
# outputs normalized box coordinates in `[cx, cy, w, h]` 
# format assuming a fixed input image size. 
# We can use the `OwlViTProcessor`'s convenient post_process() 
# method to convert the model outputs to a COCO API format 
# and retrieve rescaled coordinates (with respect to the original image sizes) 
# in `[x0, y0, x1, y1]` format.

# Target image sizes (height, width) to rescale box predictions [batch_size, 2]
target_sizes = torch.Tensor([img.size[::-1] for img in images]).to(device)

# Convert outputs (bounding boxes and class logits) to COCO API
results = processor.post_process(outputs=outputs, target_sizes=target_sizes)

# Loop over predictions for each image in the batch 
for i in range(len(images)):
    print(f"\nProcessing image {i}")
    text = text_queries[i]
    boxes, scores, labels = results[i]["boxes"], results[i]["scores"], results[i]["labels"]

    score_thresholds = 0.1
    for box, score, label in zip(boxes, scores, labels):
        box = [round(i, 2) for i in box.tolist()]

        if score >= score_thresholds:
            print(f"Detected {text[label]} with confidence {round(score.item(), 3)} at location {box}")

# # Bonus: one-shot / image-guided object detection
# # Instead of performing zero-shot detection with text inputs, 
# # we can use the OwlViTForObjectDetection.image_guided_detection() 
# # method to query an input image with a query / example image 
# # and detect similar looking objects. 
# # To do this, we simply pass in query_images instead of text
# #  to the processor to get the query_pixel_values. 
# # Note that, unlike text input, OwlViTProcessor expects 
# # one query image per target image we'd like to query for similar objects. 
# # We will also see that the output and post-processing 
# # of one-shot object detection is very similar to 
# # the zero-shot / text-guided detection.

# # Let's try this out by querying an image with cats with another random cat image.
# # For this part of the demo, we will perform image-guided object detection, 
# # post-process the results and display the predicted boundary boxes 
# # on the original input image using OpenCV.

# # Set figure size
# #%matplotlib inline
# rcParams['figure.figsize'] = 11, 8

# # Input image
# url = "http://images.cocodataset.org/val2017/000000039769.jpg"
# image = Image.open(requests.get(url, stream=True).raw)
# target_sizes = torch.Tensor([image.size[::-1]])

# # Query image 
# query_url = "http://images.cocodataset.org/val2017/000000058111.jpg"
# query_image = Image.open(requests.get(query_url, stream=True).raw)

# # Display input image and query image
# fig, ax = plt.subplots(1,2)
# ax[0].imshow(image)
# ax[1].imshow(query_image)

# plt.show()

# # Process input and query image
# inputs = processor(images=image, query_images=query_image, return_tensors="pt").to(device)

# print(f"\n")
# # Print input names and shapes
# for key, val in inputs.items():
#     print(f"{key}: {val.shape}")

# # Get predictions
# with torch.no_grad():
#     outputs = model.image_guided_detection(**inputs)

# for k, val in outputs.items():
#     if k not in {"text_model_output", "vision_model_output"}:
#         print(f"{k}: shape of {val.shape}")

# print("\nVision model outputs")
# for k, val in outputs.vision_model_output.items():
#     print(f"{k}: shape of {val.shape}")

# img = cv2.cvtColor(np.array(image), cv2.COLOR_BGR2RGB)
# outputs.logits = outputs.logits.cpu()
# outputs.target_pred_boxes = outputs.target_pred_boxes.cpu()

# results = processor.post_process_image_guided_detection(outputs=outputs, threshold=0.6, nms_threshold=0.3, target_sizes=target_sizes)
# boxes, scores = results[0]["boxes"], results[0]["scores"]

# # Draw predicted bounding boxes
# for box, score in zip(boxes, scores):
#     box = [int(i) for i in box.tolist()]

#     img = cv2.rectangle(img, box[:2], box[2:], (255,0,0), 5)
#     if box[3] + 25 > 768:
#         y = box[3] - 10
#     else:
#         y = box[3] + 25
# plt.imshow(img[:,:,::-1])
# plt.show()