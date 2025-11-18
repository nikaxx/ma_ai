# Script for creating labels
# according to yolov5 notation
# one image has a corresponding txt file
# with notation
# One row per object
# Each row is class x_center y_center width height format.
# Box coordinates must be in normalized xywh format (from 0 - 1). 
# If your boxes are in pixels, divide x_center and width by image width, 
# and y_center and height by image height.
# Class numbers are zero-indexed (start from 0).
# 7 images are missing (could not found them or copy from server)
# csv contains 3206 images
# folder with downloaded oryginals has 3199 images
# https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data
# as for now the csv with data info is prepared 
# as there is only one object (mosquito) per image

import os
import cv2
from pathlib import Path
import pandas as pd
import argparse

# Convert Pascal_Voc bb to Yolo
# return x_center, y_center, bbox_width, bbox_height
# normalized, withoin 0-1 range
# x_center and bbox_width are divided by image_width
# y_center and bbox_height are divided by image_height
def pascal_voc_to_yolo(x1, y1, x2, y2, image_w, image_h):
    return [((x2 + x1)/(2*image_w)), ((y2 + y1)/(2*image_h)), (x2 - x1)/image_w, (y2 - y1)/image_h]

# Convert Pascal_Voc bb to Yolo
# the same results
# better visibility for debugging
def xml_to_yolo_bbox(bbox, w, h):
    # xmin, ymin, xmax, ymax
    x_center = ((bbox[2] + bbox[0]) / 2) / w
    y_center = ((bbox[3] + bbox[1]) / 2) / h
    width = (bbox[2] - bbox[0]) / w
    height = (bbox[3] - bbox[1]) / h
    return [x_center, y_center, width, height]


# returns height (rows) and width (columns)
# in that order
# based on image id
def get_image_shape(original_image):
    base_image = cv2.imread(root_images + original_image)
    height, width, depth = base_image.shape #image ...e5.jpg height = 640, width = 853
    return height, width

# function to create information for label file
# from dataframe by raw_image_file_name
def prepare_image_information(original_image):
    info = ""
    return info

# find image id
def find_image_id(original_image):
    image_name = os.path.splitext(original_image)[0]
    return image_name

# creates empty text file for each corresponding image
# then write all the desired information into it
def create_text_file(image_id, image_information):
    newFilename = image_id + '.txt'
    destinationPath = os.path.join(root_annots, newFilename)
    with open(destinationPath, 'w') as f:
        f.write(image_information)
        f.close()

# path to dataset
parser = argparse.ArgumentParser()
parser.add_argument("root_dataset", help="Path to dataset folder")
args = parser.parse_args()
root_dataset = args.root_dataset

# path to images
root_images = root_dataset + "images/"

# path to annotations
root_annots = root_dataset + "labels/"

all_images = os.listdir(root_images)
print(f"Total images: {len(all_images)}")


# counter for correctly recognized images
selected_images_counter = 0
found_orientation_counter = 0
created_labels_counter = 0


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
            # create corresponding text file
            image_id = find_image_id(original_image)
            image_information = prepare_image_information(original_image)
            image_label_file = create_text_file(image_id, image_information)
            created_labels_counter += 1

    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')


print(f'Correctly created labels: {created_labels_counter} from {len(all_images)} images')
