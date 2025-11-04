"""
This script checks for the presence of EXIF data in images within a specified directory.
It processes common image formats such as .jpg, .jpeg, and .png.

Usage:
1. Set the `image_folder` variable to the path of the folder containing the images you want to check.
2. Run the script.

The script will:
- Iterate through all images in the specified directory.
- Check for the presence of EXIF data in each image.
- Print whether each image contains EXIF data or not.
- Print the EXIF tags and their values for images that contain EXIF data.
- Count and print the total number of images with EXIF data.
"""


import os
import argparse
from PIL import Image, ExifTags



def check_exif_data(image_folder, images_with_exif_counter):
    all_images = os.listdir(image_folder)
    print(f"Total images: {len(all_images)}")

    for image_file in all_images:
        image_path = os.path.join(image_folder, image_file)
        if os.path.isfile(image_path):
            if image_file.lower().endswith((".jpg", ".jpeg", ".png")):  # Process common image formats
                try:
                    with Image.open(image_path) as img:
                        exif_data = img.getexif()
                        if exif_data:
                            print(f"Image {image_file} contains EXIF data.")
                            for tag_id, value in exif_data.items():
                                tag = ExifTags.TAGS.get(tag_id, tag_id)
                                print(f"- {tag}: {value}")
                            images_with_exif_counter += 1
                        else:
                            print(f"Image {image_file} does not contain EXIF data.")
                except Exception as e:
                    print(f"Unable to process file: {image_file}!")
                    print(f"Exception: {e}!")
            else:
                print(f"File {image_file} is not an image.")
    return images_with_exif_counter

images_with_exif_counter = 0

# parse folder from command line (defaults to current directory)
parser = argparse.ArgumentParser(description="Check EXIF data presence in images.")
parser.add_argument("image_folder", nargs="?", default=".", help="Path to images folder (default: current directory)")
args = parser.parse_args()
image_folder = args.image_folder

images_with_exif_counter = check_exif_data(image_folder, images_with_exif_counter)
print(f"Images with EXIF data: {images_with_exif_counter}")