# finding original goldQ photos 
# that are listed in csv file
# python find_originals_goldq.py from a comand line
import os
import csv
from pathlib import Path
import shutil
import argparse

from dbConnect import dbConnect
import pandas as pd

dbConn = dbConnect.connect()
df = pd.read_sql('''select * from phototable''', dbConn)
df['imgRef'] = df.photo.apply(lambda x: x.split('/')[-1].split('.')[0])
dbConnect.disconnect(dbConn)

# paths from command line
parser = argparse.ArgumentParser()

parser.add_argument(
"root_dataset",
help="Path to dataset folder (must contain an 'images' subfolder)",
)
parser.add_argument(
"dst_ma_folder",
help="Path to dst ma folder",
)
args = parser.parse_args()
# path to dataset from the app
root_dataset = args.root_dataset.rstrip("/") + "/"

# path to destination temp folder in ma server
dst_ma_folder = Path(args.dst_ma_folder.rstrip("/") + "/")

# path to csv file with list of all desired images
# checking if the file exists
csv_file_name = "results_ma.csv"

list_of_filenames = []

my_csv_file_path = os.path.join("/localpath/", csv_file_name)
my_csv_file = Path(my_csv_file_path)
if my_csv_file.is_file():
    with open(my_csv_file, 'r', encoding="utf-8") as f:
        csv_reader = csv.reader(f, delimiter=',')
        line_count = 0
        for row in csv_reader:
            if line_count == 0:
                print(f'Column names are {", ".join(row)}')
                line_count += 1
            else:
                image_filename = row[0]
                list_of_filenames.append(image_filename)
                #print(f'\t{image_filename} belongs to {row[1]} class, and bounding box dimensions are: {row[2]}, {row[3]}, {row[4]}, {row[5]}.')
                line_count += 1
        print(f'Processed {line_count} lines.')
        f.close()

all_images_to_copy = len(list_of_filenames)
print(all_images_to_copy)

# counter for correctly recognized images
counter = 0
null_images_counter = 0

for image_file_name in list_of_filenames:
    try:
        # copy image to the temp folder
        image_file_name_wext = df.loc[df.imgRef == image_file_name.split('.')[0]].photo.item()
        src = os.path.join(root_dataset, image_file_name_wext)
        # check if there is a file to copy
        my_image_file = Path(src)
        if my_image_file.is_file():
        #if os.path.exists(src):
            print(f'Found file {my_image_file}')
            shutil.copy(src, dst_ma_folder)

            counter += 1
        else:
            null_images_counter += 1
            print(f"Label for file {image_file_name} not found!!!")

    except Exception as e:
        print(f'Unable to process file: {image_file_name}!')
        print(f'Exception: {e}!')

print(f'Correctly copied images: {counter} from {all_images_to_copy} images, which gives us {null_images_counter} images not copied')


# for image_file_name in list_of_filenames:
#     try:
#         # copy image to the temp folder
#         image_file_name_wext = df.loc[df.imgRef == image_file_name.split('.')[0]].photo.item()
#         src = os.path.join(root_dataset, image_file_name_wext)
#         # check if there is a file to copy
#         #my_image_file = src #Path(src)
#         # if my_image_file.is_file():
#         if os.path.exists(src):
#             print(f'Found file {src}')
#             shutil.copy(src, dst_ma_folder)
            
#             counter += 1
#         else:
#             null_images_counter += 1
#             print(f"Label for file {image_file_name} not found!!!")

#     except Exception as e:
#         print(f'Unable to process file: {image_file_name}!')
#         print(f'Exception: {e}!')

# print(f'Correctly copied images: {counter} from {all_images_to_copy} images, which gives us {null_images_counter} images not copied')