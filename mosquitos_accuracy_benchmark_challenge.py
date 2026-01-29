# Script for testing trained model 
# Model trained for the AICrowd challenge
# baseline
# Cusom yolov5 testing against testing 
# dataset, taken for the challenge purposes
# from the database
# comparing class numbers 
# of yolov5 recognized class
# with class number written in 
# corresponding csv file
# create new csv file as output
# containing: 
# "image_name", "entomologist_read", "predicted_class", "corr_rec_mosq_class"

import torch
import os
from pathlib import Path
import csv
from timeit import default_timer as timer
import pandas as pd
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
def find_mosquito_class(ground_truth_information):
    mosquito_class = ""
    if ground_truth_information is not None:
        mosquito_class = read_mosquito_class(ground_truth_information)
    return mosquito_class

# mosquito_class number is always written as a first part of the text
# and divided by space " " from the rest of the
# mosquito_class information like direction etc.
def extract_predicted_mosquito_class(extractedInformation):
    mosquito_class = ""
    if extractedInformation is not None:
        mosquito_class = str(extractedInformation.get("class").get(0))
    return mosquito_class



# read information from a text file
# text files have been prepared manually
# by reading information from image
# and writing it to the text file
def read_mosquito_class(image_information):
    result = str(image_information['image_class'])
    return result

def find_className_gt(ground_truth_information):
    result = str(ground_truth_information['species'])
    return result

def find_probability_gt(ground_truth_information):
    result = str(ground_truth_information['certainty'])
    return result

def find_ground_truth_information(original_image):
    image_information = {}
    image_information = prepare_image_information(original_image)
    return image_information

def find_predicted_mosquito_class_name(mosquito_class_predicted):
    return class_labels[int(mosquito_class_predicted)]

def extract_predicted_probability(predictedInformation):
    probability_pr = ""
    if predictedInformation is not None:
        probability_pr = str(predictedInformation.get("confidence").get(0))
    return probability_pr

# function to create information for label file
# from dataframe by raw_image_file_name
def prepare_image_information(original_image):
    info = {}
    image_data =  results_ma_df.loc[results_ma_df['img_fName'] == original_image]
    image_class = image_data['class_label'].values[0]
    coded_image_class = class_labels[int(image_class)]
    x_tl = float(image_data['bbx_xtl'].values[0])
    y_tl = float(image_data['bbx_ytl'].values[0])
    x_br = float(image_data['bbx_xbr'].values[0])
    y_br = float(image_data['bbx_ybr'].values[0])
    info['image_class'] = image_class

    info['coded_image_class'] = coded_image_class
    return info


# find image id
def find_image_id(original_image):
    image_name = os.path.splitext(original_image)[0]
    return image_name


# write row to previously created csv file
def write_row_to_csv(row):
    with open(my_csv_file, "w", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(row)


# paths from command line
parser = argparse.ArgumentParser()

parser.add_argument(
"root_dataset",
help="Path to dataset folder (must contain an 'images' subfolder)",
)
parser.add_argument(
"csv_root_dataset",
help="Path to csv root dataset",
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

# path to csv
csv_root_dataset = args.csv_root_dataset.rstrip("/") + "/"

# path to csv file with list of all desired images
# checking if the file exists
csv_file_name = "public_test.csv"

# loading prodTest1.csv to dataframe
my_csv_file_path = os.path.join(csv_root_dataset, csv_file_name)
my_csv_file = Path(my_csv_file_path)
if my_csv_file.is_file():
   results_ma_df = pd.read_csv(my_csv_file_path)
   print(results_ma_df.head())

all_images = os.listdir(root_images)
print(f"Total images: {len(all_images)}")

class_labels = {
    "aegypti":      0,
    "albopictus":   1,
    "anopheles":    2,
    "culex":        3,
    "culiseta":     4,
    "japonicus/koreicus": 5
}



# counter for correctly recognized mosquito classes
counter = 0
labels_counter = 0
corr_percentage = 0

rows = []


# Trained recognition model path
#trained_model_from_sc = 


# yolov5 challenge trained baseline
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
            class_name_predicted = "" 
            probalility_predicted = ""
            if predictedInformation:
                mosquito_class_predicted = extract_predicted_mosquito_class(predictedInformation)
                class_name_predicted = find_predicted_mosquito_class_name(mosquito_class_predicted)
                probalility_predicted = extract_predicted_probability(predictedInformation)
            else:
                # predicted class equal to -1
                # for testing purposes
                # to be consistent with test file
                # from database
                mosquito_class_predicted = "-1"
            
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

            class_name_gt = find_className_gt(ground_truth_information)
            probability_gt = find_probability_gt(ground_truth_information)
            # original checking
            # flag for marking if mosquito class has been recognized correctly by yolov5
            mosquito_class_recognized_corectly = 0
            correct_prediction = check_mosquito_class(mosquito_class_predicted, mosquito_class_entomologists)
            if correct_prediction:
                counter += 1
                mosquito_class_recognized_corectly = 1

            # create row for csv file
            row = [original_image, mosquito_class_entomologists, class_name_gt, probability_gt, \
                   mosquito_class_predicted, class_name_predicted, probalility_predicted, mosquito_class_recognized_corectly]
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
print(f'Correctly recognized mosquitos: {counter} from {len(all_images)} images and from {labels_counter} labels, \
which gives us {corr_percentage:.2f}% of accuracy')

# create a csv file to write results of yolov5 classification
# checking if the file exists
csv_file_name = "results.csv"
destinationPath = root_dataset + "/" + csv_file_name
my_csv_file = Path(destinationPath)
if not my_csv_file.is_file():
    with open(destinationPath, 'w', encoding="utf-8") as f:
        f.close()

header = ["image_name", "entomologist_read", "class_name_gt", "probability_gt", \
          "predicted_class", "class_name_pr", "probability_pr", "corr_rec_mosq_class"]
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