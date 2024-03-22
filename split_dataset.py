# script for spliting
# dataset used in AI challenge
# purpouse is to group images 
# and its annotations
# by folders

import os
import shutil
from pathlib import Path
import pandas as pd

# get key from dictionary by given value 
def get_key_by_value_dict(expert_class):
    found_key = None
    for key, value in class_labels.items():
        if expert_class == value:
            found_key = key
    return found_key


def copy_image(original_image_file):

    # copy image file
    #head_file_image, tail_file_image = os.path.split(original_image_file)
    images_destination_folder = os.path.join(albopictus_images)
    shutil.copy(original_image_file, images_destination_folder)

# find exi if orientation metadata of an image
def is_image_species_of_interest(mosquito_class_coded):
    species = False
    class_array = [1]
    if mosquito_class_coded in class_array:
        species = True
    return species


# find image id
def find_image_id(original_image):
    image_name = os.path.splitext(original_image)[0]
    return image_name

# function to create information for label file
# from dataframe by raw_image_file_name
def prepare_image_class_coded(original_image):
    image_data =  results_ma_df.loc[results_ma_df['fName'] == original_image]
    expert_class = image_data['target'].values[0]
    coded_expert_class = class_labels[expert_class]
    return coded_expert_class





class_labels = {
    "aegypti":      0,
    "albopictus":   1,
    "anopheles":    2,
    "culex":        3,
    "culiseta":     4,
    "japonicus/koreicus": 5
}

# path to dataset
root_dataset = "/home/monika/datasets_not_sync/datasets_for_manipulations/downloaded_fromAICrowd/"

# path to images
root_images = root_dataset + "final/"


# path to csv file with list of all desired images and its labels
labels_file = "/home/monika/datasets_not_sync/datasets_for_manipulations/downloaded_fromAICrowd/phase2_train_v0.csv"

# loading labels.csv to dataframe
results_ma_file_path = os.path.join(root_dataset, labels_file)

# checking if the file exists
results_ma_csv_file = Path(results_ma_file_path)
if results_ma_csv_file.is_file():
   results_ma_df = pd.read_csv(results_ma_file_path)
   print(results_ma_df.head())
   df_rows, df_columns = results_ma_df.shape

# create albopictus folder inside root folder
albopictus_images = os.path.join(root_dataset, "albopictus")
if not os.path.exists(albopictus_images):
    os.makedirs(albopictus_images)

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

# iterate over files in
# that directory
for original_image in all_images:
    try:
        original_image_file = os.path.join(root_images, original_image)
        # checking if it is a file
        if os.path.isfile(original_image_file):
            # find images belonging only to albopictus class
            image_class_coded = prepare_image_class_coded(original_image)
            image_class_name = get_key_by_value_dict(image_class_coded)
            if image_class_name:
                labels_counter += 1
            else:
                print(f"Label for file {original_image} not found!!!")
                notFound.append(original_image)
            print(image_class_name)

            if_image_species = is_image_species_of_interest(image_class_coded)
            if if_image_species:
                found_species_counter += 1
                print(f"Class of image {original_image} is: {image_class_name}")
                print(f"image {original_image} is going to be selected") 
                copy_image(original_image_file)
                selected_images_counter += 1 
            else:
                print(f'Image does not belong to interesting class {original_image}')

    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')

print(f'Found species: {found_species_counter} from {len(all_images)} images and from {all_annotations} labels, \
which gives us {selected_images_counter} images with class from "albopictus"')
    # class_array = [1]
    # if mosquito_class_coded in class_array:
    #     species = True
    # return species


# find image id
def find_image_id(original_image):
    image_name = os.path.splitext(original_image)[0]
    return image_name

# function to create information for label file
# from dataframe by raw_image_file_name
def prepare_image_class_coded(original_image):
    image_data =  results_ma_df.loc[results_ma_df['fName'] == original_image]
    expert_class = image_data['target'].values[0]
    coded_expert_class = class_labels[expert_class]
    return coded_expert_class




# checking if the file exists
results_ma_csv_file = Path(results_ma_file_path)
if results_ma_csv_file.is_file():
   results_ma_df = pd.read_csv(results_ma_file_path)
   print(results_ma_df.head())
   df_rows, df_columns = results_ma_df.shape

# create albopictus folder inside root folder
albopictus_images = os.path.join(root_dataset, "albopictus")
if not os.path.exists(albopictus_images):
    os.makedirs(albopictus_images)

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


class_labels = {
    "aegypti":      0,
    "albopictus":   1,
    "anopheles":    2,
    "culex":        3,
    "culiseta":     4,
    "japonicus/koreicus": 5
}



# iterate over files in
# that directory
for original_image in all_images:
    try:
        original_image_file = os.path.join(root_images, original_image)
        # checking if it is a file
        if os.path.isfile(original_image_file):
            # find images belonging only to albopictus class
            image_class_coded = prepare_image_class_coded(original_image)
            image_class_name = get_key_by_value_dict(image_class_coded)
            if image_class_name:
                labels_counter += 1
            else:
                print(f"Label for file {original_image} not found!!!")
                notFound.append(original_image)
            print(image_class_name)

            if_image_species = is_image_species_of_interest(image_class_coded)
            if if_image_species:
                found_species_counter += 1
                print(f"Class of image {original_image} is: {image_class_name}")
                print(f"image {original_image} is going to be selected") 
                copy_image(original_image_file)
                selected_images_counter += 1 
            else:
                print(f'Image does not belong to interesting class {original_image}')

    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')

print(f'Found species: {found_species_counter} from {len(all_images)} images and from {all_annotations} labels, \
that are copied into {albopictus_images} directory.')
