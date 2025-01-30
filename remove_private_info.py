"""
This script removes metadata (EXIF data) from images in a specified directory and saves the cleaned images to an output directory.
It processes common image formats such as .jpg, .jpeg, and .png.

Usage:
1. Set the `image_directory` variable to the path of the folder containing the images you want to clean.
2. Set the `output_directory` variable to the path of the folder where you want to save the cleaned images.
3. Run the script.

The script will:
- Ensure the output directory exists.
- Iterate through all images in the input directory.
- Remove metadata from each image and save the cleaned image to the output directory.
"""

import os
from PIL import Image

# Define directories
image_directory = "/home/monika/Documents/jae_beca/Conexion-BCB/datasets/original_roboflow/images/"  # Replace with the folder containing images
output_directory = "/home/monika/Documents/jae_beca/Conexion-BCB/datasets/mosquito_dataset_no_exif_long_names/images/"  # Replace with the folder to save cleaned images

# Ensure the output directory exists
os.makedirs(output_directory, exist_ok=True)

def remove_metadata(input_path, output_path):
    try:
        # Open the image
        with Image.open(input_path) as img:
            # Remove metadata by saving a copy without EXIF
            data = list(img.getdata())  # Extract image pixel data
            clean_image = Image.new(img.mode, img.size)  # Create a new image without metadata
            clean_image.putdata(data)  # Assign pixel data to the new image
            clean_image.save(output_path, format=img.format)  # Save it
            print(f"Metadata removed: {output_path}")
    except Exception as e:
        print(f"Failed to process {input_path}: {e}")

# Process all images in the directory
for filename in os.listdir(image_directory):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):  # Process common image formats
        input_path = os.path.join(image_directory, filename)
        output_path = os.path.join(output_directory, filename)
        remove_metadata(input_path, output_path)

print("All images have been processed. Metadata has been removed.")
