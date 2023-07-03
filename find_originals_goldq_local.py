# finding original goldQ photos 
# that are listed in csv file
import os
import csv
from pathlib import Path
import shutil

# path to dataset from the app
root_dataset = "/home/webuser/webapps/tigaserver/media/tigapics/" #ma server

# path to destination temp folder in ma server
dst_ma_folder = Path("/home/mfalk/temp_golq_originals/")

# path to csv file with list of all desired images
# checking if the file exists
csv_file_name = "results_ma.csv"

# path to dataset
local_root_dataset = "/home/monika/Documents/datasets/datasets_for_manipulations/goldQ_2023/goldQ_2023_analitics/"

list_of_filenames = []

my_csv_file_path = os.path.join(local_root_dataset, csv_file_name)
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
        #scp ma:/home/webuser/webapps/tigaserver/media/tigapics/fffee184-69c1-4e3d-8dfa-3060ae571dae.jpg ma:/home/mfalk/temp_golq_originals/
        src = os.path.join(root_dataset, image_file_name)
        # check if there is a file to copy
        my_image_file = Path(src)
        if my_image_file.is_file():
            #shutil.copy(src, dst_ma_folder)
            counter += 1
        else:
            null_images_counter += 1
            print(f"Label for file {image_file_name} not found!!!")

    except Exception as e:
        print(f'Unable to process file: {image_file_name}!')
        print(f'Exception: {e}!')

#scp ma:/home/webuser/webapps/tigaserver/media/tigapics/fffee184-69c1-4e3d-8dfa-3060ae571dae.jpg ma:/home/mfalk/temp_golq_originals/

print(f'Correctly copied images: {counter} from {all_images_to_copy} images, which gives us {null_images_counter} images not copied')