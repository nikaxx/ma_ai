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

def copy_image_and_label(original_image_file, image_label_file):

    # copy image file
    #head_file_image, tail_file_image = os.path.split(original_image_file)
    images_destination_folder = os.path.join(selected_images_images)
    shutil.copy(original_image_file, images_destination_folder)
    
    # copy label file
    #head, tail = os.path.split(image_label_file)
    labels_destination_folder = os.path.join(selected_images_labels)
    shutil.copy(image_label_file, labels_destination_folder)

# find exi if orientation metadata of an image
def is_image_species_of_interest(mosquito_class_entomologists):
    species = False
    class_array = ['0', '1', '2', '3', '4', '5']
    if mosquito_class_entomologists in class_array:
        species = True
    return species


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

# path to dataset
parser = argparse.ArgumentParser()
parser.add_argument("root_dataset", help="Path to dataset folder")
parser.add_argument("selected_images", help="Path to output folder where selected images and labels will be copied")

args = parser.parse_args()
root_dataset = args.root_dataset.rstrip("/") + "/"

# path to images
root_images = root_dataset + "images/"

# path mosquito_labels folder
species_labels = root_dataset + "labels/"


# path to selected_images folder
selected_images = args.selected_images.rstrip("/") + "/"

# create images folder inside selected_images folder
selected_images_images = os.path.join(selected_images, "images")
if not os.path.exists(selected_images_images):
    os.makedirs(selected_images_images)

# create labels inside selected_images folder
selected_images_labels = os.path.join(selected_images, "labels")
if not os.path.exists(selected_images_labels):
    os.makedirs(selected_images_labels)

all_images = os.listdir(root_images)
print(f"Total images: {len(all_images)}")

all_annotations = os.listdir(species_labels)
print(f"Total annotations : {len(all_annotations)}")

# counter for correctly recognized images
selected_images_counter = 0
found_species_counter = 0
selected_labels_counter = 0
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
            # find correcponding exif metadata (orientation)
            image_id = find_image_id(original_image)
            image_label_file = find_image_label(image_id)

            ground_truth_information = find_ground_truth_information(original_image)
            mosquito_class_entomologists = find_mosquito_class(ground_truth_information)
            if ground_truth_information:
                labels_counter += 1
            else:
                print(f"Label for file {original_image} not found!!!")
                notFound.append(original_image)
            print(mosquito_class_entomologists)

            if_image_species = is_image_species_of_interest(mosquito_class_entomologists)
            if if_image_species:
                found_species_counter += 1
                print(f"Class of image {original_image} is: {mosquito_class_entomologists}")
                print(f"image {original_image} is going to be selected") 
                copy_image_and_label(original_image_file, image_label_file)
                selected_images_counter += 1 
                selected_labels_counter += 1
            else:
                print(f'Image does not belong to interesting class {original_image}')

    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')

print(f'Found species: {found_species_counter} from {len(all_images)} images and from {len(all_annotations)} labels, \
which gives us {selected_images_counter} images with class from "0" to "5", \
and {selected_images_counter} labels, \
that are copied into {selected_images} directory.')
