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
    full_transormed_name = original_image
    image_data =  results_ma_df.loc[results_ma_df['photofName'] == full_transormed_name]
    expert_class = image_data['target'].values[0]
    aima_class = image_data['aimaClass'].values[0]
    x_tl = float(image_data['bbx_xtl'].values[0])
    y_tl = float(image_data['bbx_ytl'].values[0])
    x_br = float(image_data['bbx_xbr'].values[0])
    y_br = float(image_data['bbx_ybr'].values[0])
    image_height, image_width = get_image_shape(original_image)

    #x_center, y_center, bbox_width, bbox_height
    yolo_data = pascal_voc_to_yolo(x_tl, y_tl, x_br, y_br, image_width, image_height)
    # changing lables into coded class
    coded_aima_class_= class_labels[aima_class]
    info = str(coded_aima_class_) + " " + " ".join([str(i) for i in yolo_data])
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
root_dataset = "/home/monika/datasets_not_sync/datasets_for_manipulations/challenge_23/"

# path to images
root_images = root_dataset + "images/"

# path to annotations
root_annots = root_dataset + "labels/"

all_images = os.listdir(root_images)
print(f"Total images: {len(all_images)}")

# all_annotations = os.listdir(root_annots)
# print(f"Total annotations : {len(all_annotations)}")

# path to csv file with list of all desired images
# checking if the file exists
results_ma_file_name = "labels.csv"

# loading results_ma.csv to dataframe
results_ma_file_path = os.path.join(root_dataset, results_ma_file_name)
results_ma_csv_file = Path(results_ma_file_path)
if results_ma_csv_file.is_file():
   results_ma_df = pd.read_csv(results_ma_file_path)
   print(results_ma_df.head())


# counter for correctly recognized images
selected_images_counter = 0
found_orientation_counter = 0
created_labels_counter = 0

# manualy label mapping
# classes
# 0 aegypti
# 1 albopictus
# 2 culex
# 3 japonicus-koreicus 
# 4 other_species
# 5 xblurred
class_labels = {
    "aegypti":      0,
    "albopictus":   1,
    "anopheles":    2,
    "culex":        3,
    "culiseta":     4,
    "japonicus/koreicus": 5,
    "other_species": 6,
    "xblurred": 7,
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

#                                        fName  width  height  x_tl  y_tl  x_br  y_br        xc        yc    bbox_w    bbox_h         target
# 0  3e8bb9c8-f24f-4492-9345-5eaeef3c2354.jpeg   3024    4032  1623   432  2231   994  0.637235  0.176835  0.201058  0.139385  other_species
# 1  7b6cde42-bb4b-41a7-8e97-afff68891855.jpeg   1200    1600   476   540   950  1057  0.594167  0.499063  0.395000  0.323125  other_species
# 2  bf71f1dd-be5a-492f-90d5-6a8a13c53cc9.jpeg   1800    4000    46   530   876  1237  0.256111  0.220875  0.461111  0.176750  other_species
# 3  3b75d5b2-4cfd-4359-a1db-4c9019911274.jpeg   1024    2275   351  1021   574  1239  0.451660  0.496703  0.217773  0.095824  other_species
# 4  823f4488-600e-447d-b103-4b722ee7134c.jpeg   1166    2592   189   408  1080  1259  0.544168  0.321566  0.764151  0.328318  other_species