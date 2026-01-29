# renaming images without extension
# downloaded from GBIF but somehow renamed

import os
from pathlib import Path
import argparse

# paths from command line
parser = argparse.ArgumentParser()
parser.add_argument(
    "root_folder",
    help="Path to the root folder containing images",
)
args = parser.parse_args()
# path to dataset
root_folder = args.root_folder.rstrip("/") + "/"

all_subfolders = os.listdir(root_folder)
print(f"Total subfolders: {len(all_subfolders)}")

# counter for correctly recognized dates
counter = 0
rows = []

#for path, subdirs, files in os.walk(ma_folder):
for path, subdirs, files in os.walk(root_folder):
    for file_name in files:
        # checking if it is a file
        original_image_file = os.path.join(path, file_name)
        if os.path.isfile(original_image_file):
            try:
                # add extension os.rename(filename, base_file + ".text")
                subdir = os.path.basename(os.path.dirname(original_image_file))
                subdir_split = subdir.split("-")[1]
                newname = file_name + "_" + subdir_split + ".jpg"
                path_new_file = os.path.join(path, newname)
                os.rename(original_image_file, path_new_file)
                counter +=1
                print(os.path.join(path, file_name))
            except Exception as e:
                print(f'Unable to process file: {file_name}!')
                print(f'Exception: {e}!')
print(counter)