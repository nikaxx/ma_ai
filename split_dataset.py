# script for spliting
# dataset used in AI challenge
# purpouse is to group images 
# and its annotations
# by folders

import os
import shutil
from pathlib import Path
import pandas as pd
import csv
import argparse

# copy image to the designated folder
def copy_image(original_image_file, image_class_name):
    if image_class_name == "japonicus/koreicus":
        image_class_name = image_class_name.replace("/", "_") 
    images_destination_folder = os.path.join(root_dataset, image_class_name)
    #shutil.copy(original_image_file, images_destination_folder)

# copy image data into appriopriate csv in the designated folder
def copy_image_information(original_image, image_class_name):
    image_data =  labels_df.loc[labels_df['img_fName'] == original_image]
    if image_class_name == "japonicus/koreicus":
        image_class_name = image_class_name.replace("/", "_") 
    images_destination_folder = os.path.join(root_dataset, image_class_name)

    # path to csv file with list of all desired images
    csv_file_name = image_class_name + "_labels.csv"

    row = image_data.values[0]

    #TODO 
    # change japonicus/koreicus to japonicus-koreicus
    # checking if the file exists
    labels_file_path = os.path.join(images_destination_folder, csv_file_name)
    if os.path.exists(labels_file_path):
        
        # creates new text file for each corresponding image
        with open(labels_file_path, 'a', newline = '') as csvfile:
            
            # Writing an data from csv row to create a row in new css file
            csv.writer(csvfile).writerow(row)


# find image id
def find_image_id(original_image):
    image_name = os.path.splitext(original_image)[0]
    return image_name

# function to get assigned class name
# to the image
def get_image_class(original_image):
    image_data =  labels_df.loc[labels_df['img_fName'] == original_image]
    expert_class = image_data['class_label'].values[0]
    return expert_class


class_labels = {
    "aegypti":      0,
    "albopictus":   1,
    "anopheles":    2,
    "culex":        3,
    "culiseta":     4,
    "japonicus/koreicus": 5
}

# paths from command line
parser = argparse.ArgumentParser()
parser.add_argument(
"root_dataset",
help="Path to dataset folder (must contain an 'images' subfolder)",
)

parser.add_argument(
"labels_file",
help="Path to the labels CSV file",
)

args = parser.parse_args()

# path to dataset
root_dataset = args.root_dataset.rstrip("/") + "/"

# path to images
root_images = root_dataset + "final/"


# path to csv file with list of all desired images and its labels
labels_file = args.labels_file.rstrip("/") + "/"

# loading labels.csv to dataframe
labels_file_path = os.path.join(root_dataset, labels_file)

# checking if the file exists
labels_file_csv_file = Path(labels_file_path)
if labels_file_csv_file.is_file():
   labels_df = pd.read_csv(labels_file_path)
   print(labels_df.head())
   df_rows, df_columns = labels_df.shape

# create folder for each class inside root folder
# folder created for japonicus/koreicus is japonicus_koreicus
for key in class_labels:

    # Replace forward slash with underscore in folder name
    # japonicus/koreicus 
    folder_name = key.replace("/", "_") 
    
    folder_path = os.path.join(root_dataset, folder_name)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    else:
        print(f"Folder '{folder_path}' already exists.")

    # path to csv file with list of all desired images
    csv_file_name = folder_name + "_labels.csv"

    # checking if the file exists
    labels_file_path = os.path.join(folder_path, csv_file_name)
    if not os.path.exists(labels_file_path):
        
        # opening existing csv file with labels
        with open(labels_file_csv_file, 'r', newline='') as labels_all_csv: 
            
            # creates empty text file for each corresponding image
            with open(labels_file_path, 'w', newline = '') as new_csvfile:
                
                # reading header from csv file containing all annotations
                reader = csv.reader(labels_all_csv)
                header = next(reader)

                #writing header into new csv file
                writer = csv.writer(new_csvfile)
                writer.writerow(header)

    else:
        print(f"Csv file '{labels_file_path}' already exists.")


   

all_images = os.listdir(root_images)
print(f"Total images: {len(all_images)}")



all_annotations = df_rows
print(f"Total annotations : {all_annotations}")

# counter for correctly recognized images
selected_images_counter = 0
found_species_counter = 0
counter = 0
labels_counter = 0

notFound = []

# Create appropriate counters for each class
photo_counts = {}
for key in class_labels:
    if key == "japonicus/koreicus":
        key = key.replace("/", "_") 
    counter_name = key + "_counter"
    photo_counts[counter_name] = 0


# iterate over files in
# that directory
for original_image in all_images:
    try:
        original_image_file = os.path.join(root_images, original_image)
        # checking if it is a file
        if os.path.isfile(original_image_file):
            # find images belonging each of the six classes
            image_class_name = get_image_class(original_image)
            # todo fix labels counters to count labels
            if image_class_name:
                labels_counter += 1
            else:
                print(f"Label for file {original_image} not found!!!")
                notFound.append(original_image)
            # todo fix images counters 
            # photo_counts[counter_name] = 0
            # to could images
            copy_image(original_image_file, image_class_name)
            copy_image_information(original_image, image_class_name)

    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')

# Todo fix final message to display labels counters and photos counters
print(f'Found species: {found_species_counter} from {len(all_images)} images and from {all_annotations} labels, \
which gives us {selected_images_counter} images with class from "albopictus"')

# class_label
# aegypti                 47
# albopictus            4612
# anopheles               84
# culex                 4563
# culiseta               622
# japonicus/koreicus     429
# the number of created files and annotations are correct. Need olny to crorrect display message