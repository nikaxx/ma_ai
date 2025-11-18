# Script for testing isInsect model
# against test dataset
# comparing if images is claffified as insect 
# with image that has a bounding box 
# we assume that if image has a bounding box 
# there is an insect in the image
# corresponding label file
# create new csv file as output
# containing: 
#"image_name", "isInsect_groundTruth", "isInsect_predicted", "corr_rec_isInsect"

import torch
import os
from pathlib import Path
import csv
from timeit import default_timer as timer
from torchvision import transforms
import pandas as pd
import numpy as np
import torchvision         
from torch.utils.data import Dataset, DataLoader
import argparse

try:
    from PIL import Image, ExifTags, ImageOps
except ImportError:
    import Image

# first filter isInsect#

# PIL library exif checking and correcting orientation
# is Insect is using PIL to open image 
def imgOpen(imgPth):

    pilImg = Image.open(imgPth).convert('RGB')

    img_exif = pilImg.getexif()
    orientation = 0
    if img_exif is not None:
        for key, val in img_exif.items():
            if key in ExifTags.TAGS and key == 274:
                orientation = val
    if orientation > 1:
        pilImg = ImageOps.exif_transpose(pilImg)

    return pilImg

def bbox2tlbr(bbox):
    return [(bbox[0], bbox[1]), (bbox[2], bbox[3])]

# isInsect model to make a binary classification
_rawNorm = ([0.61800831, 0.57129184, 0.52785762], [0.07639834, 0.08574163, 0.09442848])

class isInsect():

    def __init__(self):

        self.model = torch.load(isInsect_model_path, map_location = 'cpu')
        self.model.eval()

        self.transform =  transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            #transforms.Normalize(mean = _rawNorm[0], std = _rawNorm[1])
            transforms.Normalize(mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225])
        ])

    def infer(self, imgPath):

        input = self.transform(imgOpen('%s/%s' %(root_images, imgPath)))[None, :]
        with torch.no_grad():
            output = self.model(input)
            scores = torch.nn.functional.softmax(output, dim = 1).numpy()
        return scores


class Cropper():

    def __init__(self):

        self.model = torch.load(cropper_model_path, map_location = 'cpu')
        self.model.eval()

        self.transform =  transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            #transforms.Normalize(mean = _rawNorm[0], std = _rawNorm[1])
            transforms.Normalize(mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225])
        ])

    def infer(self, imgPath):

        image = transforms.ToTensor()(imgPath)
        bbox = [(0, 0), (0, 0)]
        with torch.no_grad():
            inp = image.unsqueeze(1)
            out = self.model(inp)[0]
            if len(out['boxes']):
                scores = out['scores'].detach().numpy()
                boxes = np.round(out['boxes'].numpy(), 0).astype(int)
                bbox = bbox2tlbr(boxes[np.argmax(scores)])
        return bbox


#  preprocessing image for cropper
def preprocess_image_cropper(original_image_file):
    pilImg = imgOpen(original_image_file)
    return pilImg


def preprocess_image(original_image_file):
    pilImg = imgOpen(original_image_file)
    preprocessed_image = is_insectModel.transform(pilImg)
    return preprocessed_image

def find_className_gt(ground_truth_information):
    result = str(ground_truth_information['species'])
    return result

def find_probability_gt(ground_truth_information):
    result = str(ground_truth_information['certainty'])
    return result

# mosquito_class number is always written as a first part of the text
# and divided by space " " from the rest of the
# mosquito_class information like direction etc.
def find_mosquito_class(ground_truth_information):
    mosquito_class = ""
    if ground_truth_information is not None:
        mosquito_class = read_mosquito_class(ground_truth_information)
    return mosquito_class

# classifying image by isInsect cnn
# (mosquito class and bounding box )
# what if there is an image with more 
# mosquitos in the image
def classify_image(preprocessed_image):
    image_information = None
    with torch.no_grad():
        result = is_insectModel.model(preprocessed_image[None,:])

        #numpy ndarray
        scores = torch.nn.functional.softmax(result, dim =1).numpy()
    print(scores)
    if scores.size == 0:
        print('No results from isInsect model!')
    else:
        image_information = scores
    #    'classes': ['insect', 'not-insect'],
    return image_information


# classifying image by isInsect cnn
# (mosquito class and bounding box )
# what if there is an image with more 
# mosquitos in the image
def cropp_image(original_image_file):
    image_information = None
    image_information = cropper_model.infer(original_image_file)
    return image_information

# checks if mosquito class (manually classified)
# is present in image information
def check_is_insect_prediction(isInsect_predicted, isInsect_groundTruth):
    correct_prediction = False
    if isInsect_groundTruth == isInsect_predicted:
        correct_prediction = True
    return correct_prediction

# mosquito_class number is always written as a first part of the text
# and divided by space " " from the rest of the
# mosquito_class information like direction etc.
def find_is_insect(ground_truth_information):
    is_insect = ""
    mosquito_class = ground_truth_information['image_class']
    if mosquito_class is not None:
            # 1 - is insect, 0 - not insect
        if mosquito_class == -1:
            # -1 are the "off_topic" 
            # background images
            # with no mosquito in it
            is_insect = "0"
        else:
            # insect present in the photo
            is_insect = "1" 
        # insect is present in the picture if class prediction is present
        # if mosquioto class is different than -1 
        # we assume that an insect is present in the ptoho
        # for the testing purpose I created labels with -1 value
        # which indicated that there is no insect in the picture
    return is_insect

def find_predicted_mosquito_class_name(isInsect_predicted):
    return isInsect_labels[int(isInsect_predicted)]

def extract_predicted_probability(predictedInformation):
    probability_pr = ""
    if predictedInformation is not None:
        #'classes': ['insect', 'not-insect'],
        index_of_max_value = predictedInformation.argmax()
        if index_of_max_value == 0:
            probability_pr = predictedInformation[0][0]
        else:
            probability_pr = predictedInformation[0][1] 
        # 1 - is insect, 0 - not insect
    return probability_pr

# mosquito_class number is always written as a first part of the text
# and divided by space " " from the rest of the
# mosquito_class information like direction etc.
def extract_predicted_mosquito_class(extractedInformation):
    mosquito_class = ""
    #'classes': ['insect', 'not-insect'],
    index_of_max_value = extractedInformation.argmax()
    if index_of_max_value == 0:
        mosquito_class = "1"
    else:
        mosquito_class = "0" 
    # 1 - is insect, 0 - not insect
    return mosquito_class

# read information from a text file
# text files have been prepared manually
# by reading information from image
# and writing it to the text file
def read_mosquito_class(image_information):
    result = str(image_information['image_class'])
    return result

def find_ground_truth_information(original_image):
    image_information = {}
    image_information = prepare_image_information(original_image)
    return image_information


# function to create information for label file
# from dataframe by raw_image_file_name
def prepare_image_information(original_image):
    info = {}
    image_data =  results_ma_df.loc[results_ma_df['photofName'] == original_image]
    image_class = image_data['target'].values[0]
    certainty = image_data['certainty'].values[0]
    species = image_data['species'].values[0]
    coded_image_class = class_labels[int(image_class)]
    info['image_class'] = image_class
    info['certainty'] = certainty
    info['species'] = species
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

# paths and model files from command line
parser = argparse.ArgumentParser()
parser.add_argument(
    "root_dataset",
    help="Path to dataset folder (must contain 'images/' and 'labels/' subfolders)"
)
parser.add_argument(
    "csv_root_dataset",
    help="Path to folder containing the benchmark CSV file"
)
parser.add_argument(
    "isInsect_model_path",
    help="Path to isInsect model .pth file"
)
parser.add_argument(
    "cropper_model_path",
    help="Path to cropper model .pth file"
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
csv_file_name = "prodTest1.csv"

# loading prodTest1.csv to dataframe
my_csv_file_path = os.path.join(csv_root_dataset, csv_file_name)
my_csv_file = Path(my_csv_file_path)
if my_csv_file.is_file():
   results_ma_df = pd.read_csv(my_csv_file_path)
   print(results_ma_df.head())

all_images = os.listdir(root_images)
print(f"Total images: {len(all_images)}")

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

#'classes': ['insect', 'not-insect'],
isInsect_labels = {
    1: "insect",
    0: "not-insect"
}

# counter for correctly recognized mosquito classes
counter = 0
labels_counter = 0
corr_percentage = 0

rows = []



# Trained recognition model paths (provided via arguments)
isInsect_model_path = args.isInsect_model_path
is_insectModel = isInsect()

cropper_model_path = args.cropper_model_path
cropper_model = Cropper()

start = timer()
notFound = []

for original_image in all_images:
    try:
        original_image_file = os.path.join(root_images, original_image)
        # checking if it is a file
        if os.path.isfile(original_image_file):

            # is insect part
            # # preprocessing image
            # preprocessed_image = preprocess_image(original_image_file)
            # # classifying image by isInsect model
            # predictedInformation = classify_image(preprocessed_image)


            # cropper
            # preprocessing image
            preprocessed_image = preprocess_image_cropper(original_image_file)
            predictedInformation = cropp_image(preprocessed_image)

            print(f'You are watching: {original_image}')
            
            isInsect_predicted = ""
            class_name_predicted = "" 
            probalility_predicted = ""
            if predictedInformation is not None:
                isInsect_predicted = extract_predicted_mosquito_class(predictedInformation)
                class_name_predicted = find_predicted_mosquito_class_name(isInsect_predicted)
                probalility_predicted = extract_predicted_probability(predictedInformation)

            print("Predicted mosquito class:")
            print(isInsect_predicted)
  
            print("Image classified by entomologists:")
            ground_truth_information = find_ground_truth_information(original_image)
            mosquito_class_entomologists = find_mosquito_class(ground_truth_information)
            if ground_truth_information:
                labels_counter += 1
            else:
                print(f"Label for file {original_image} not found!!!")
                notFound.append(original_image)
            #print(mosquito_class_entomologists)

            class_name_gt = find_className_gt(ground_truth_information)
            probability_gt = find_probability_gt(ground_truth_information)
            # original checking
            # flag for marking if mosquito class has been recognized correctly by isInsect cnn
            mosquito_class_recognized_corectly = 0
                
            isInsect_groundTruth = find_is_insect(ground_truth_information)
            print(isInsect_groundTruth)

            # original checking
            # flag for marking if mosquito class has been recognized correctly by isInsect cnn
            isInsect_recognized_corectly = 0
            correct_prediction = check_is_insect_prediction(isInsect_predicted, isInsect_groundTruth)
            if correct_prediction:
                counter += 1
                isInsect_recognized_corectly = 1

            # create row for csv file
            row = [original_image, mosquito_class_entomologists, class_name_gt, probability_gt, isInsect_groundTruth, \
                   isInsect_predicted, class_name_predicted, probalility_predicted, isInsect_recognized_corectly]

            rows.append(row)
            print(f"Finished file reading, file {original_image} read correctly!")
    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')
end = timer()
# counting how many percentage of isInsect have been recognized properly
if (counter):
    corr_percentage = counter / labels_counter * 100
    not_recognized = len(all_images) - counter
# print results
print(f'Correctly recognized images: {counter} from {len(all_images)} images and from {labels_counter} labels, which gives us {corr_percentage:.2f}% of accuracy')
print(f'{not_recognized} images not recognized correctly')

# create a csv file to write results of yolov5 classification
# checking if the file exists
csv_file_name = "results.csv"
destinationPath = root_dataset + "/" + csv_file_name
my_csv_file = Path(destinationPath)
if not my_csv_file.is_file():
    with open(destinationPath, 'w', encoding="utf-8") as f:
        f.close()

header = ["image_name", "entomologist_read", "class_name_gt", "probability_gt", "isInsect_groundTruth", \
          "predicted_class", "class_name_pr", "probability_pr", "corr_rec_isInsect"]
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
