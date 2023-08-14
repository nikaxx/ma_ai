# Script for creating labels
# according to yolov5 notation
# one image has a corresponding txt file
# with notation
# One row per object
# Each row is class x_center y_center width height format.
# Adjusted to create labels especially for 
# second phase of Mosquito Alert 2023
# AICrowd challenge 
# Box coordinates must be in normalized xywh format (from 0 - 1). 
# If your boxes are in pixels, divide x_center and width by image width, 
# and y_center and height by image height.
# Class numbers are zero-indexed (start from 0).
# csv contains 2835 images
# folder with downloaded oryginals has 3199 images
# https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data
# as for now the csv with data info is prepared 
# as there is only one object (mosquito) per image
# udpated version
# prepared to create labels
# for second phase of the competition. 

import os
import cv2
from pathlib import Path
import pandas as pd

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
def prepare_image_information(image_id):
    info = ""
    # extension = ".jpeg"
    # # Add the extension to the filename
    # filename_with_extension = image_id + extension
    image_data =  labels_df.loc[labels_df['photofName'] == image_id]
    image_class = image_data['aimaClass'].values[0]
    x_tl = float(image_data['bbx_xtl'].values[0])
    y_tl = float(image_data['bbx_ytl'].values[0])
    x_br = float(image_data['bbx_xbr'].values[0])
    y_br = float(image_data['bbx_ybr'].values[0])
    image_height, image_width = get_image_shape(original_image)

    #x_center, y_center, bbox_width, bbox_height
    yolo_data = pascal_voc_to_yolo(x_tl, y_tl, x_br, y_br, image_width, image_height)
    # changing koreicus and japonicus into one class
    # koreicus-japonicus
    if image_class == 'japonicus/koreicus':
        image_class = 'japonicus-koreicus'
    coded_image_class = class_labels[image_class]
    info = str(coded_image_class) + " " + " ".join([str(i) for i in yolo_data])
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
#root_dataset = "/home/monika/datasets_not_sync/datasets_for_manipulations/goldQ_2023_v2/ma/"
root_dataset = "/home/monika/datasets_not_sync/datasets_for_manipulations/challenge_23v0.2-rc/super_private/"

# path to images
root_images = root_dataset + "images/"

# create lables folder inside root folder
labels_folder = os.path.join(root_dataset, "labels")
if not os.path.exists(labels_folder):
    os.makedirs(labels_folder)

# path to annotations
root_annots = root_dataset + "labels/"

all_images = os.listdir(root_images)
print(f"Total images: {len(all_images)}")

# all_annotations = os.listdir(root_annots)
# print(f"Total annotations : {len(all_annotations)}")

# path to csv file with list of all desired images
# checking if the file exists
labels_file_name = "private_v2.csv"

# loading results_ma.csv to dataframe
labels_file_path = os.path.join(root_dataset, labels_file_name)
results_csv_file = Path(labels_file_path)
if results_csv_file.is_file():
   labels_df = pd.read_csv(labels_file_path)
   print(labels_df.head())


# counter for correctly recognized images
found_orientation_counter = 0
created_labels_counter = 0

# manualy label mapping
# classes

class_labels = {
    "aegypti":      0,
    "albopictus":   1,
    "anopheles":    2,
    "culex":        3,
    "culiseta":     4,
    "japonicus-koreicus": 5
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
            # create corresponding text file
            image_id = find_image_id(original_image)
            image_information = prepare_image_information(image_id)
            image_label_file = create_text_file(image_id, image_information)
            created_labels_counter += 1

    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')


print(f'Correctly created labels: {created_labels_counter} from {len(all_images)} images')


# image_height, image_width = 2215, 1024
# yolo_bbox = pascal_voc_to_yolo(329, 963, 544, 1372, image_width, image_height)
# print(yolo_bbox)

# bbox = [329, 963, 544, 1372]
# yolo_bbox2 =  xml_to_yolo_bbox(bbox, image_width, image_height)
# print(yolo_bbox2)
#                                    img_fName  img_w  img_h  bbx_xtl  bbx_ytl  bbx_xbr  bbx_ybr class_label
# 0  7da34b96-7e59-4cc3-b17a-941aeac34c4f.jpeg   3000   4000      874      978     2455     2048       culex
# 1  adcb2b38-a1d9-4273-80a4-a5310b3316c0.jpeg   1024   1365      436      637      662      843  albopictus
# 2  859a6265-b344-4dc4-9374-f8fa912af356.jpeg    492   1024      155      266      370      507       culex
# 3  5a68b7d8-9271-4421-8710-c18b5fba444c.jpeg   1876   2059      628      637     1191     1362    culiseta
# 4  fca38243-5e61-4d81-a5fd-9aae3b585713.jpeg   3024   4032     1117     1101     1803     2062       culex