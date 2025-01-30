"""
This script checks for the presence of privacy-sensitive EXIF data in images within a specified directory.
It processes common image formats such as .jpg, .jpeg, and .png.

Usage:
1. Set the `image_folder` variable to the path of the folder containing the images you want to check.
2. Run the script.

The script will:
- Iterate through all images in the specified directory.
- Check for the presence of privacy-sensitive EXIF data in each image.
- Print whether each image contains sensitive EXIF data or not.
- Print the sensitive EXIF tags and their values for images that contain them.
- Count and print the total number of images with sensitive EXIF data.
"""

import os
from PIL import Image, ExifTags

def check_exif_data(image_folder):
    privacy_sensitive_tags = {
        'GPSInfo', 'Make', 'Model', 'Software', 'DateTime', 'DateTimeOriginal', 'DateTimeDigitized', 'UserComment'
    }
    images_with_sensitive_exif_counter = 0

    all_images = os.listdir(image_folder)
    print(f"Total images: {len(all_images)}")

    for image_file in all_images:
        image_path = os.path.join(image_folder, image_file)
        if os.path.isfile(image_path):
            try:
                with Image.open(image_path) as img:
                    exif_data = img.getexif()
                    if exif_data:
                        contains_sensitive_info = False
                        for tag_id, value in exif_data.items():
                            tag = ExifTags.TAGS.get(tag_id, tag_id)
                            if tag in privacy_sensitive_tags:
                                contains_sensitive_info = True
                                print(f"Image {image_file} contains sensitive EXIF data: {tag} - {value}")
                        if contains_sensitive_info:
                            images_with_sensitive_exif_counter += 1
                        else:
                            print(f"Image {image_file} does not contain sensitive EXIF data.")
                    else:
                        print(f"Image {image_file} does not contain EXIF data.")
            except Exception as e:
                print(f"Unable to process file: {image_file}!")
                print(f"Exception: {e}!")
        else:
            print(f"File {image_file} is not an image.")
    return images_with_sensitive_exif_counter

# Example usage
image_folder = "/home/monika/Documents/jae_beca/Conexion-BCB/datasets/mosquito_dataset_no_exif_long_names/images/"
images_with_sensitive_exif_counter = check_exif_data(image_folder)
print(f"Images with sensitive EXIF data: {images_with_sensitive_exif_counter}")
