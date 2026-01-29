# cutting bounding boxes from images
# Bounding boxes are in YOLO v5 Pytorch format

import os
import csv
from pathlib import Path
import argparse

# paths from command line
parser = argparse.ArgumentParser()
parser.add_argument(
"root_dataset",
help="Path to dataset folder (must contain an 'images' subfolder)",
)
args = parser.parse_args()
# path to dataset
root_dataset = args.root_dataset.rstrip("/") + "/"

# path to images from Mosquito Alert
ma_folder = root_dataset + "cropped_images_ma/"

# path to images from internet
internet_folder = root_dataset + "cropped_images_internet/"

all_subfolders = os.listdir(root_dataset)
print(f"Total subfolders: {len(all_subfolders)}")

all_ma_images = os.listdir(ma_folder)
print(f"Total ma subfolders : {len(all_ma_images)}")

all_internet_images = os.listdir(internet_folder)
print(f"Total internet subfolders : {len(all_internet_images)}")

# counter for correctly recognized dates
counter = 0
rows = []

for path, subdirs, files in os.walk(ma_folder):
#for path, subdirs, files in os.walk(internet_folder):
    for file_name in files:
        try:
            # create row for csv file
            subdir = os.path.basename(path)
            row = [file_name, subdir, "", "", "", ""]
            rows.append(row)
            counter +=1
            print(os.path.join(path, file_name))
        except Exception as e:
            print(f'Unable to process file: {file_name}!')
            print(f'Exception: {e}!')
print(counter)

# create a csv file to write results of OCR reading
# checking if the file exists
csv_file_name = "results.csv"
destinationPath = root_dataset + "/" + csv_file_name
my_csv_file = Path(destinationPath)
if not my_csv_file.is_file():
    with open(destinationPath, 'w', encoding="utf-8") as f:
        f.close()


header = ["image_name", "class", "x_tl", "x_br", "y_tl", "y_br"]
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

