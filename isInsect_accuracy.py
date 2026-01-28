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
        with torch.no_grad:
            output = self.model(input)
            scores = torch.nn.functional.softmax(output, dim = 1).numpy()
        return scores

def preprocess_image(original_image_file):
    pilImg = imgOpen(original_image_file)
    preprocessed_image = is_insectModel.transform(pilImg)
    return preprocessed_image



# classifying image by yolov5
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
def find_is_insect(ground_truth_text):
    is_insect = ""
    my_list = ground_truth_text[0].split('\t')
    mosquito_class = my_list[0]
    if mosquito_class is not None:
            # 1 - is insect, 0 - not insect
        if mosquito_class == str(9):
            # added class 9 just for testing purposes
            # only for images with no insect in it
            is_insect = "0"
        else:
            # insect present in the photo
            is_insect = "1" 
        # insect is present in the picture if class prediction is present
        # if mosquioto class is different than 9
        # we assume that an insect is present in the ptoho
        # for the testing purpose I created labels with "9" value
        # which indicated that there is no insect in the picture
    return is_insect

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
# paths from command line
parser = argparse.ArgumentParser()
parser.add_argument(
"root_dataset",
help="Path to dataset folder (must contain an 'images' subfolder)",
)

parser.add_argument(
"isInsect_model_path",
help="Path to isInsect model",
)
args = parser.parse_args()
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


# paths from command line
parser = argparse.ArgumentParser()
parser.add_argument(
"root_dataset",
help="Path to dataset folder (must contain an 'images' subfolder)",
)

parser.add_argument(
"isInsect_model_path",
help="Path to isInsect model",
)
args = parser.parse_args()

# path to dataset
root_dataset = args.root_dataset.rstrip("/") + "/"

# 8 pictures dataset, with only one picture having insect on it
#root_dataset = "smalldummydataset"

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
not_recognized = 0
rows = []


# Trained recognition model path
isInsect_model_path = args.isInsect_model_path.rstrip("/") + "/"
# isInsectModel
is_insectModel = isInsect()

start = timer()
notFound = []

for original_image in all_images:
    try:
        original_image_file = os.path.join(root_images, original_image)
        # checking if it is a file
        if os.path.isfile(original_image_file):
            # preprocessing image
            preprocessed_image = preprocess_image(original_image_file)
            # classifying image by isInsect model
            predictedInformation = classify_image(preprocessed_image)
            print(f'You are watching: {original_image}')
            isInsect_predicted = ""
            if predictedInformation is not None:
                isInsect_predicted = extract_predicted_mosquito_class(predictedInformation)

            print("Predicted mosquito class:")
            print(isInsect_predicted)

            print("Image classified by entomologists:")
            ground_truth_information = find_ground_truth_information(original_image)
  
            if ground_truth_information:
                labels_counter += 1
            else:
                print(f"Label for file {original_image} not found!!!")
                notFound.append(original_image)
                
            isInsect_groundTruth = find_is_insect(ground_truth_information)
            print(isInsect_groundTruth)

            # original checking
            # flag for marking if mosquito class has been recognized correctly by yolov5
            isInsect_recognized_corectly = 0
            correct_prediction = check_is_insect_prediction(isInsect_predicted, isInsect_groundTruth)
            if correct_prediction:
                counter += 1
                isInsect_recognized_corectly = 1

            # create row for csv file
            # row = [original_image, corresponding_information, extractedInformation, similarity, mosquito_class_recognized_corectly]
            row = [original_image, isInsect_groundTruth, isInsect_predicted, isInsect_recognized_corectly]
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

header = ["image_name", "isInsect_groundTruth", "isInsect_predicted", "corr_rec_isInsect"]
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