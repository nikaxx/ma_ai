# Script for testing trained model
# of yolov5 against test dataset
# comparing class numbers 
# of yolov5 recognized class
# with class number written in 
# corresponding label file
# create new csv file as output
# containing: 
#"image_name", "entomologist_read", "predicted_class", "corr_rec_mosq_class"

import torch
import os
from pathlib import Path
import cv2
import csv
from timeit import default_timer as timer
from difflib import SequenceMatcher
import argparse

try:
    from PIL import Image
except ImportError:
    import Image


# classifying image by yolov5
# (mosquito class and bounding box )
# what if there is an image with more 
# mosquitos in the image
def classify_image(image):
    image_information = {}
    result = yolov5_model(image)
    result_df = result.pandas().xyxy[0]
    if result_df.empty:
        print('No results from yolov5 model!')
    else:
        image_information = result_df.to_dict()
    # for detection in result:
    #     text =   detection[1][0]
    #     lines += text + "\n"
    return image_information

# checks if mosquito class (manually classified)
# is present in image information
def check_mosquito_class(mosquito_class_predicted, mosquito_class_entomologists):
    correct_prediction = False
    if mosquito_class_entomologists == mosquito_class_predicted:
        correct_prediction = True
    return correct_prediction

# mosquito_class number is always written as a first part of the text
# and divided by space " " from the rest of the
# mosquito_class information like direction etc.
def find_mosquito_class(ground_truth_text):
    mosquito_class = ""
    my_list = ground_truth_text[0].split('\t')
    if my_list[0] is not None:
        mosquito_class = my_list[0]
    return mosquito_class

# mosquito_class number is always written as a first part of the text
# and divided by space " " from the rest of the
# mosquito_class information like direction etc.
def extract_predicted_mosquito_class(extractedInformation):
    mosquito_class = ""
    if extractedInformation is not None:
        mosquito_class = str(extractedInformation.get("class").get(0))
    return mosquito_class


# # checks if mosquito class (manually classified)
# # is present in image information
# def check_mosquito_class(extractedInformation, corresponding_text):
#     found_information = False
#     mosquito_class = find_mosquito_class(corresponding_text)
#     if mosquito_class in extractedInformation:
#         found_information = True
#     return found_information


# # mosquito_class number is always written as a first part of the text
# # and divided by tabulator "/t" from the rest of the
# # mosquito_class information like direction etc.
# def find_mosquito_class(corresponding_text):
#     mosquito_class = ""
#     my_list = corresponding_text[0].split('\t')
#     if my_list[0] is not None:
#         mosquito_class = my_list[0]
#     return mosquito_class


# read information from a text file
# text files have been prepared manually
# by reading information from image
# and writing it to the text file
def read_mosquito_class(my_file):
    with open(my_file, "r", encoding="utf-8") as f:
        data = f.readlines()
        result = "".join(data)
    return result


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


# find image id
def find_image_id(original_image):
    image_name = os.path.splitext(original_image)[0]
    return image_name


# write row to previously created csv file
def write_row_to_csv(row):
    with open(my_csv_file, "w", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(row)


# # function to calculate how similar are information extracted by yolov5
# # and the information manually read from image by human
# def calculate_similarity(corresponding_information, extractedInformation):
#     similarity = SequenceMatcher(None, corresponding_information, extractedInformation).ratio()
#     similarity_str = str(round(similarity, 2))
#     return similarity_str

# path to dataset
# paths from command line
parser = argparse.ArgumentParser()

parser.add_argument(
"root_dataset",
help="Path to dataset folder (must contain an 'images' subfolder)",
)

parser.add_argument(
"trained_model_pretrained",
help="Path to trained model",
)
args = parser.parse_args()

# path to dataset 
root_dataset = args.root_dataset.rstrip("/") + "/"

# path to transformed images
root_images = root_dataset + "images/"

# path mosquito_labels folder
species_labels = root_dataset + "labels/"

all_images = os.listdir(root_images)
print(f"Total images: {len(all_images)}")

# counter for correctly recognized mosquito classes
counter = 0
labels_counter = 0
corr_percentage = 0

rows = []


# Trained recognition model path
#trained_model_from_sc = 
trained_model_pretrained = args.trained_model_pretrained.rstrip("/") + "/"


#yolov5_model 
yolov5_model = torch.hub.load('ultralytics/yolov5', 'custom', path = trained_model_pretrained, force_reload = True)

start = timer()
notFound = []

for original_image in all_images:
    try:
        original_image_file = os.path.join(root_images, original_image)
        # checking if it is a file
        if os.path.isfile(original_image_file):
            # opening testing image
            # classifying image by yolov5 model
            predictedInformation = classify_image(original_image_file)
            print(f'You are watching: {original_image}')
            mosquito_class_predicted = ""
            if predictedInformation:
                mosquito_class_predicted = extract_predicted_mosquito_class(predictedInformation)

            print("Predicted mosquito class:")
            print(mosquito_class_predicted)

            print("Image classified by entomologists:")
            ground_truth_information = find_ground_truth_information(original_image)
            mosquito_class_entomologists = find_mosquito_class(ground_truth_information)
            if ground_truth_information:
                labels_counter += 1
            else:
                print(f"Label for file {original_image} not found!!!")
                notFound.append(original_image)
            print(mosquito_class_entomologists)

            # original checking
            # flag for marking if mosquito class has been recognized correctly by yolov5
            mosquito_class_recognized_corectly = 0
            correct_prediction = check_mosquito_class(mosquito_class_predicted, mosquito_class_entomologists)
            if correct_prediction:
                counter += 1
                mosquito_class_recognized_corectly = 1
            # similarity checking (how similar is yolov5 classification reading from manual image reading)
            # maybe later introduce similarity, but how?
            #similarity = calculate_similarity(corresponding_information, extractedInformation)
            # create row for csv file
            #row = [original_image, corresponding_information, extractedInformation, similarity, mosquito_class_recognized_corectly]
            row = [original_image, mosquito_class_entomologists, mosquito_class_predicted, mosquito_class_recognized_corectly]
            rows.append(row)
            print(f"Finished file reading, file {original_image} read correctly!")
    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')
end = timer()
# counting how many percentage of mosquito_class have been recognized properly
if (counter):
    corr_percentage = counter / labels_counter * 100
# print results
print(f'Correctly recognized mosquitos: {counter} from {len(all_images)} images and from {labels_counter} labels, which gives us {corr_percentage:.2f}% of accuracy')

# create a csv file to write results of yolov5 classification
# checking if the file exists
csv_file_name = "results.csv"
destinationPath = root_dataset + "/" + csv_file_name
my_csv_file = Path(destinationPath)
if not my_csv_file.is_file():
    with open(destinationPath, 'w', encoding="utf-8") as f:
        f.close()

#header = ["image_name", "manually_read", "predicted_class", "similarity", "mosquito_class_recognized_corectly"]
header = ["image_name", "entomologist_read", "predicted_class", "corr_rec_mosq_class"]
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
print(end - start)
print(notFound)