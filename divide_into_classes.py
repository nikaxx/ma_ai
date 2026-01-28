# create a new subset of dataset
# containing only
# classes with species of mosquito
# no other_spcecies
# nor blurred classes

import cv2
import os
from PIL import Image, ExifTags, ImageOps
import shutil
from PIL.ExifTags import TAGS 
from pathlib import Path
import argparse

def copy_image_and_label(original_image_file, image_label_file, mosquito_class):
    
    # root folder for each image class
    root_class_folder = os.path.join(root_classes, mosquito_class)
    
    # copy image file
    images_destination_folder = os.path.join(root_class_folder, "images")
    shutil.copy(original_image_file, images_destination_folder)
    
    # copy label file
    labels_destination_folder = os.path.join(root_class_folder, "labels")
    shutil.copy(image_label_file, labels_destination_folder)


# find image id
def find_image_id(original_image):
    image_name = os.path.splitext(original_image)[0]
    return image_name

# finding corresponding txt file with annotation
def find_image_label(image_id):
    image_label_file = ''
    for filename in os.listdir(species_labels):
        f = os.path.join(species_labels, filename)
        # checking if it is a file
        if os.path.isfile(f):
            # find correcponding label file
            image_label_id = find_image_id(filename)
            if image_id == image_label_id:
                image_label_file = f
    return image_label_file

# find ground truth information from text file
def find_ground_truth_information(original_image):
    # check if file already exists
    file_id = find_image_id(original_image)
    text_file_name = file_id + ".txt"
    destinationPath = os.path.join(species_labels + text_file_name)
    my_file = Path(destinationPath)
    mosquito_class = ""
    if my_file.is_file():
        if os.path.getsize(my_file) > 0:
            mosquito_class = read_mosquito_class(destinationPath)
    return mosquito_class



# mosquito_class number is always written as a first part of the text
# and divided by space " " from the rest of the
# mosquito_class information like direction etc.
def find_mosquito_class(ground_truth_text):
    mosquito_class = ""
    my_list = ground_truth_text[0].split('\t')
    if my_list[0] is not None:
        mosquito_class = my_list[0]
    return mosquito_class

# read information from a text file
# text files have been prepared manually
# by reading information from image
# and writing it to the text file
def read_mosquito_class(my_file):
    with open(my_file, "r", encoding="utf-8") as f:
        data = f.readlines()
        result = "".join(data)
    return result


def find_predicted_mosquito_class_name(mosquito_class_predicted):
    return class_labels[int(mosquito_class_predicted)]

# path to dataset
# paths from command line
parser = argparse.ArgumentParser()
parser.add_argument(
"root_dataset",
help="Path to dataset folder (must contain an 'images' subfolder)",
)
parser.add_argument(
"root_classes",
help="Path to dataset folder (must contain an selected 'images' subfolder)",
)

args = parser.parse_args()
# path to dataset
root_dataset = args.root_dataset.rstrip("/") + "/"

# path to images
root_images = root_dataset + "images/"

# path mosquito_labels folder
species_labels = root_dataset + "labels/"


# path to selected_images folder
root_classes = args.root_classes.rstrip("/") + "/"


# # create images folder inside selected_images folder
# selected_images_images = os.path.join(selected_images, "images")
# if not os.path.exists(selected_images_images):
#     os.makedirs(selected_images_images)

# # create labels inside selected_images folder
# selected_images_labels = os.path.join(selected_images, "labels")
# if not os.path.exists(selected_images_labels):
#     os.makedirs(selected_images_labels)

all_images = os.listdir(root_images)
print(f"Total images: {len(all_images)}")

all_annotations = os.listdir(species_labels)
print(f"Total annotations : {len(all_annotations)}")

# counter for correctly recognized images
copied_images_counter = 0
copied_labels_counter = 0
counter = 0
labels_counter = 0

notFound = []

class_labels = {
    0: "aegypti",
    1: "albopictus",
    2: "anopheles",
    3: "culex",
    4: "culiseta",
    5: "japonicus-koreicus",
    6: "other_species",
    7: "xblurred",
    -1:  "off_topic"
}

# iterate over files in
# that directory
for original_image in all_images:
    try:
        original_image_file = os.path.join(root_images, original_image)
        # checking if it is a file
        if os.path.isfile(original_image_file):

            image_id = find_image_id(original_image)
            image_label_file = find_image_label(image_id)

            ground_truth_information = find_ground_truth_information(original_image)
            mosquito_class = find_mosquito_class(ground_truth_information)
            if ground_truth_information:
                labels_counter += 1
            else:
                print(f"Label for file {original_image} not found!!!")
                notFound.append(original_image)
            print(mosquito_class)
            mosquito_class_name = find_predicted_mosquito_class_name(mosquito_class)
            copy_image_and_label(original_image_file, image_label_file, mosquito_class_name)
            copied_images_counter += 1 
            copied_labels_counter += 1

    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')

print(f'Copied images: {copied_images_counter} from {len(all_images)} images and \
{copied_labels_counter} copied labels, from {len(all_annotations)} labels, \
that are copied into {root_classes} directory.')
