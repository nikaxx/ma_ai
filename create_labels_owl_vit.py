# Script for creating labels
# according to top, left, bottom, right notation
# Using pre trained neural network model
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
import pandas as pd

try:
    from PIL import Image
except ImportError:
    import Image

# runing image against OWL-ViT
# neural network getting bounding boxes

def detect_objects(oryginal_image):
    #image_information = {}

    # Create empty DataFrame
    #               xtl     ytl   xbr   ybr     score       label
    COLUMN_NAMES=['xmin','ymin','xmax','ymax','confidence','name']
    result_df = pd.DataFrame(columns=COLUMN_NAMES)
    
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

    # print(f"\n")
    # for k, val in outputs.items():
    #     if k not in {"text_model_output", "vision_model_output"}:
    #         print(f"{k}: shape of {val.shape}")

    # print("\nText model outputs")
    # for k, val in outputs.text_model_output.items():
    #     print(f"{k}: shape of {val.shape}")

    # print("\nVision model outputs")
    # for k, val in outputs.vision_model_output.items():
    #     print(f"{k}: shape of {val.shape}")
    
    # # Get prediction logits
    # logits = torch.max(outputs["logits"][0], dim=-1)
    # scores = torch.sigmoid(logits.values).cpu().detach().numpy()

    # # Get prediction labels and boundary boxes
    # labels = logits.indices.cpu().detach().numpy()
    # boxes = outputs["pred_boxes"][0].cpu().detach().numpy()

    # Target image sizes (height, width) to rescale box predictions [batch_size, 2]
    target_sizes = torch.Tensor([image.size[::-1]])

    # Convert outputs (bounding boxes and class logits) to COCO API
    results = processor.post_process(outputs=outputs, target_sizes=target_sizes)

    # Loop over predictions for each image in the batch 

    print(f"\nProcessing image")
    i = 0 
    text = text_queries[i]
    boxes, scores, labels = results[i]["boxes"], results[i]["scores"], results[i]["labels"]

    for box, score, label in zip(boxes, scores, labels):
        box = [round(i, 2) for i in box.tolist()]

        if score >= score_thresholds:
            label_value = text[label]
            score_value = round(score.item(), 3)
            print(f"Detected {label_value} with confidence {score_value} at location {box}")
            # Add Row to DataFrame
            list_row = [box[0], box[1], box[2], box[3], score_value, label_value]
            result_df.loc[len(result_df)] = list_row

    if result_df.empty:
        print('No results from OWL-ViT model!')
    # else:
    #     image_information = result_df.to_dict()
        #print(result_df)

# yolov5 results_df example:

#           xmin         ymin         xmax        ymax  confidence  class   name
# 0  1392.732422  2125.708496  1763.091797  2602.24707    0.846915      3  culex

# OWL-ViT example

#      xmin    ymin    xmax    ymax  confidence    name
# 0  278.64  564.61  650.68  907.28       0.716  insect

    # uncomment if you want to see or /and save the images of mosquito and bboxes and probalility
    # TODO fix it for OWL-ViT model
    # result.show()

    return result_df


# threshold to eliminate low probability predictions
score_thresholds = 0.1


# Text queries to search the image for
# text_queries = ["mosquito", "insect"]
# text_queries = [["mosquito", "insect", "a photo of a mosquito", "a photo of a insect"]]
# text_queries = [["mosquito", "insect", "a photo of a mosquito", "a photo of a insect"]]
# text_queries = [["mosquito"]]
text_queries = [["insect"]]

# Use GPU if available
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"device: {device}") 
# Print response: "device: cpu"


# path to dataset
#root_dataset = "/home/monika/datasets_not_sync/datasets_for_manipulations/challenge_phase1_owl_vit_testing/public_train10/"
root_dataset = "/home/monika/datasets_not_sync/datasets_for_manipulations/challenge_phase1_owl_vit_testing/public_train/"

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

start = timer()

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
            object_name = ""
            object_confidence = ""
            # object_bbox = [0, 0, 0, 0]
            object_xmin = 0
            object_ymin = 0
            object_xmax = 0
            object_ymax = 0

            if not predictedInformation.empty:
                # itareate through the amount of detected objects
                df_predictedInformation = predictedInformation.reset_index()  # make sure indexes pair with number of rows
                for index, row in df_predictedInformation.iterrows():
                    print(row['xmin'], row['confidence'])
                    # COLUMN_NAMES=['xmin','ymin','xmax','ymax','confidence','name']

                    #  bbox = [xmin, ymin, xmax, ymax]
                    object_xmin = row['xmin']
                    object_ymin = row['ymin']
                    object_xmax = row['xmax']
                    object_ymax = row['ymax']
  
                    object_name = row['name']
                    object_confidence = row['confidence']

                    created_labels_counter += 1
                    #print(f"Predicted mosquito class: {mosquito_class_name_predicted} with {float(mosquito_class_confidence):.2f} confidence score.")
                    #print(mosquito_class_name_predicted)
               
                    # create a row for each object detected
                    row = [original_image, object_name, object_confidence, 
                        object_xmin, object_ymin, object_xmax, object_ymax]
                    rows.append(row)
            print(f"Finished file reading, file {original_image} read correctly!")

    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')
end = timer()
# counting how many percentage of mosquito_class have been recognized properly
if (counter):
    corr_percentage = counter / labels_counter * 100
print(f'Correctly created labels: {created_labels_counter} from {len(all_images)} images')

# create a csv file to write results of yolov5 classification
# checking if the file exists
csv_file_name = "results_OWL_ViT.csv"
destinationPath = root_dataset + "/" + csv_file_name
my_csv_file = Path(destinationPath)
if not my_csv_file.is_file():
    with open(destinationPath, 'w', encoding="utf-8") as f:
        f.close()

header = ["image_name", "predicted_object_name", "confidence_score", "xmin", "ymin", "xmax", "ymax"]
# create columns in csv files
if os.path.getsize(my_csv_file) == 0:
    with open(my_csv_file, "w", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        try:
            for row in rows:
                wr.writerow(row)
        except Exception as e:
            print(f'Unable to process row: {row}!')
            print(f'Exception: {e}!')

print(f'end: {end} - start: {start} = {end - start} (time in seconds)')
# print(end - start)
