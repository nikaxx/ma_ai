# Script for creating labels
# according to top, left, bottom, right notation
# Using pre trained neural etwork model
# OWL-ViT

# Set-up environment and imports
import os
import cv2
from pathlib import Path
import pandas as pd
from skimage.io import imread, imshow
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import rcParams
from PIL import Image
from transformers import OwlViTProcessor, OwlViTForObjectDetection
from transformers.image_utils import ImageFeatureExtractionMixin
import csv
from timeit import default_timer as timer
from difflib import SequenceMatcher
import glob
from IPython.display import Image, display

try:
    from PIL import Image
except ImportError:
    import Image

# runing image against OWL-ViT
# neural network getting bounding boxes

def detect_objects(oryginal_image):
    image_information = {}
    image = imread(oryginal_image)
    image = Image.fromarray(np.uint8(image)).convert("RGB")

    # Process image and text inputs
    inputs = processor(text=text_queries, images=image, return_tensors="pt").to(device)

    # Print input names and shapes
    for key, val in inputs.items():
        print(f"{key}: {val.shape}")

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
    
    # Get prediction logits
    logits = torch.max(outputs["logits"][0], dim=-1)
    scores = torch.sigmoid(logits.values).cpu().detach().numpy()

    # Get prediction labels and boundary boxes
    labels = logits.indices.cpu().detach().numpy()
    boxes = outputs["pred_boxes"][0].cpu().detach().numpy()

    # Target image sizes (height, width) to rescale box predictions [batch_size, 2]
    target_sizes = torch.Tensor([img.size[::-1] for img in images]).to(device)

    # Convert outputs (bounding boxes and class logits) to COCO API
    results = processor.post_process(outputs=outputs, target_sizes=target_sizes)

    # Loop over predictions for each image in the batch 

    print(f"\nProcessing image")
    boxes, scores, labels = results["boxes"], results["scores"], results["labels"]

    for box, score, label in zip(boxes, scores, labels):
        box = [round(i, 2) for i in box.tolist()]

        if score >= score_thresholds:
            print(f"Detected {text_queries[label]} with confidence {round(score.item(), 3)} at location {box}")




    # result = yolov5_model(image)
    # result_df = result.pandas().xyxy[0]
    # if result_df.empty:
    #     print('No results from yolov5 model!')
    # else:
    #     image_information = result_df.to_dict()
    # # for detection in result:
    # #     text =   detection[1][0]
    # #     lines += text + "\n"

    # # uncomment if you want to see or /and save the images of mosquito and bboxes and probalility
    # # result.show()
    # result.save()
    return image_information


# threshold to eliminate low probability predictions
score_thresholds = 0.1


# Text queries to search the image for
# text_queries = ["mosquito", "insect"]
# text_queries = [["mosquito", "insect", "a photo of a mosquito", "a photo of a insect"]]
text_queries = ["mosquito", "insect", "a photo of a mosquito", "a photo of a insect"]

# Use GPU if available
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"device: {device}") 
# Print response: "device: cpu"


# path to dataset
root_dataset = "/home/monika/datasets_not_sync/datasets_for_manipulations/challenge_phase1_owl_vit_testing/public_train10/"

# path to images
root_images = root_dataset + "images/"

# path to annotations
# root_annots = root_dataset + "labels/"

all_images = os.listdir(root_images)
print(f"Total images: {len(all_images)}")

# counter for correctly created insect bounding box
counter = 0
labels_counter = 0
corr_percentage = 0
start = timer()
notFound = []
rows = []

# Load pretrained model and processor
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")

# Set model in evaluation mode
model = model.to(device)
model.eval()

# threshold to eliminate low probability predictions
score_thresholds = 0.1

# # prepare batch of images
# images = [imread(os.path.join(root_images, img)) for img in all_images]
# images = [Image.fromarray(np.uint8(img)).convert("RGB") for img in images]



# counter for correctly recognized images
found_orientation_counter = 0
created_labels_counter = 0

# manualy label mapping
# <key>: <value>,
# classes

class_labels = {
    "aegypti":      0,
    "albopictus":   1,
    "anopheles":    2,
    "culex":        3,
    "culiseta":     4,
    "japonicus/koreicus": 5
}



# iterate over images in
# root_images directory
# that contains raw images 
# corresponding to raw_image_file_name 
# column in csv
for original_image in all_images:
    try:
        original_image_file = os.path.join(root_images, original_image)
        # checking if it is a file
        if os.path.isfile(original_image_file):
                        # opening testing image
            print(f'You are watching: {original_image}')
            # detecting object by OWL-ViT model
            predictedInformation = detect_objects(original_image_file)
            mosquito_class_name_predicted = ""
            mosquito_class_number_predicted = ""
            mosquito_class_confidence = ""
            mosquito_class_bbox = [0, 0, 0, 0]

            # if predictedInformation:
            #     mosquito_class_name_predicted = extract_predicted_mosquito_class_name(predictedInformation)
            #     mosquito_class_number_predicted = extract_predicted_mosquito_class_number(predictedInformation)
            #     mosquito_class_confidence = extract_predicted_mosquito_class_confidence(predictedInformation)
            #     mosquito_class_bbox = extract_predicted_mosquito_bbox(predictedInformation)
                
            #print(f"Predicted mosquito class: {mosquito_class_name_predicted} with {float(mosquito_class_confidence):.2f} confidence score.")
            #print(mosquito_class_name_predicted)
            #  bbox = [xmin, ymin, xmax, ymax]
            row = [original_image, mosquito_class_name_predicted, mosquito_class_number_predicted, mosquito_class_confidence, 
                   mosquito_class_bbox[0], mosquito_class_bbox[1], mosquito_class_bbox[2], mosquito_class_bbox[3]]
            rows.append(row)
            print(f"Finished file reading, file {original_image} read correctly!")

    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')


print(f'Correctly created labels: {created_labels_counter} from {len(all_images)} images')


