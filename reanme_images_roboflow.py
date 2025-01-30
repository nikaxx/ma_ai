"""
This script renames image files in a specified directory by removing the '.rf.<hash>' part of the filename
and preserving the original file extension. It also renames the corresponding YOLOv8 annotation text files
to match the new image filenames. The renamed files are saved to an output directory.

Usage:
1. Set the `image_folder` variable to the path of the folder containing the images you want to rename.
2. Set the `label_folder` variable to the path of the folder containing the corresponding YOLOv8 annotation files.
3. Set the `output_image_folder` variable to the path of the folder where you want to save the renamed images.
4. Set the `output_label_folder` variable to the path of the folder where you want to save the renamed annotation files.
5. Run the script.

The script will:
- Ensure the output directories exist.
- Iterate through all images in the input directory.
- Rename each image by removing the '.rf.<hash>' part of the filename and preserving the original file extension.
- Rename the corresponding annotation text file to match the new image filename.
- Save the renamed files to the output directories.
- Check if each renamed image has an associated annotation file and print a warning if any are missing.
"""

import os
import re
import shutil

def rename_files(image_folder, label_folder, output_image_folder, output_label_folder):
    # Define the regex pattern to match the filenames
    pattern = re.compile(r'(.+)_jpg\.rf\.\w+\.jpg|(.+)_JPG\.rf\.\w+\.jpg|(.+)_jpeg\.rf\.\w+\.jpg|(.+)_png\.rf\.\w+\.jpg|(.+)_PNG\.rf\.\w+\.jpg')

    # List all files in the image and label folders
    all_images = os.listdir(image_folder)
    all_labels = os.listdir(label_folder)
    print(f"Total images: {len(all_images)}")
    print(f"Total labels: {len(all_labels)}")

    # Create the output folders if they don't exist
    if not os.path.exists(output_image_folder):
        os.makedirs(output_image_folder)
    if not os.path.exists(output_label_folder):
        os.makedirs(output_label_folder)

    renamed_images_counter = 0
    renamed_labels_counter = 0

    for image_file in all_images:
        image_path = os.path.join(image_folder, image_file)
        if os.path.isfile(image_path):
            match = pattern.match(image_file)
            if match:
                original_extension = os.path.splitext(image_file)[1]
                new_name = f"{match.group(1) or match.group(2) or match.group(3) or match.group(4) or match.group(5)}{original_extension}"
                new_image_path = os.path.join(output_image_folder, new_name)
                shutil.copy(image_path, new_image_path)
                #print(f"Copied and renamed {image_file} to {new_name}")
                renamed_images_counter += 1

                # Rename corresponding label file
                label_file = f"{os.path.splitext(image_file)[0]}.txt"
                if label_file in all_labels:
                    label_path = os.path.join(label_folder, label_file)
                    new_label_name = f"{os.path.splitext(new_name)[0]}.txt"
                    new_label_path = os.path.join(output_label_folder, new_label_name)
                    shutil.copy(label_path, new_label_path)
                    #print(f"Copied and renamed {label_file} to {new_label_name}")
                    renamed_labels_counter += 1
                else:
                    print(f"No corresponding label file found for {image_file}")
            else:
                print(f"File {image_file} does not match the pattern.")
        else:
            print(f"File {image_file} is not a valid file.")

    print(f"Renamed images: {renamed_images_counter}")
    print(f"Renamed labels: {renamed_labels_counter}")

    # Check if each image has an associated label file
    all_files_have_labels = True
    for image_file in os.listdir(output_image_folder):
        image_name = os.path.splitext(image_file)[0]
        label_file = f"{image_name}.txt"
        if not os.path.exists(os.path.join(output_label_folder, label_file)):
            print(f"Warning: No label file found for image {image_file}")
            all_files_have_labels = False

    if all_files_have_labels:
        print("All images have an associated label file.")

# Example usage
image_folder = "/home/monika/Documents/jae_beca/Conexion-BCB/datasets/mosquito_dataset_no_exif_long_names/images/"
label_folder = "/home/monika/Documents/jae_beca/Conexion-BCB/datasets/mosquito_dataset_no_exif_long_names/labels/"
output_image_folder = "/home/monika/Documents/jae_beca/Conexion-BCB/datasets/mosquito_dataset_v1/images/"
output_label_folder = "/home/monika/Documents/jae_beca/Conexion-BCB/datasets/mosquito_dataset_v1/labels/"
rename_files(image_folder, label_folder, output_image_folder, output_label_folder)