"""
This script selects 25 images randomly with an approximately equal distribution among 3 classes,
copies them to separate folders for each class, and displays the images with their class names.
The annotations are in YOLOv8 format.

Usage:
1. Set the `txt_folder` variable to the path of the folder containing the YOLO text files.
2. Set the `image_folder` variable to the path of the folder containing the images.
3. Set the `output_folder` variable to the path of the folder where the images will be copied.
4. Set the `class_names` variable to a list of your actual class names.
5. Run the script.

The script will:
- Load YOLOv8 annotations from text files.
- Select 25 images randomly with an approximately equal distribution among 3 classes.
- Copy the selected images to separate folders for each class.
- Display the 25 images with their class names.
"""

import os
import random
import shutil
from collections import defaultdict
from PIL import Image
import matplotlib.pyplot as plt

def load_annotations(txt_folder):
    annotations = defaultdict(list)
    for filename in os.listdir(txt_folder):
        if filename.endswith(".txt"):
            with open(os.path.join(txt_folder, filename), 'r') as file:
                for line in file:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = parts[0]  # Correctly extract class_id from the annotation line
                        image_name = filename.replace('.txt', '.jpg')  # Assuming image files are .jpg
                        annotations[class_id].append(image_name)
    return annotations

def select_images(annotations, total_images, num_classes):
    selected_images = defaultdict(list)
    images_per_class = total_images // num_classes
    extra_images = total_images % num_classes

    for class_id, images in annotations.items():
        num_images = images_per_class + (1 if extra_images > 0 else 0)
        selected_images[class_id] = random.sample(images, min(num_images, len(images)))
        if extra_images > 0:
            extra_images -= 1

    return selected_images

def copy_images(selected_images, image_folder, output_folder, class_names):
    os.makedirs(output_folder, exist_ok=True)
    total_copied = 0
    for class_id, images in selected_images.items():
        class_name = class_names[int(class_id)]  # Ensure class_id is an integer
        class_folder = os.path.join(output_folder, class_name)
        os.makedirs(class_folder, exist_ok=True)
        for image_name in images:
            image_path = os.path.join(image_folder, image_name)
            if os.path.isfile(image_path):
                output_path = os.path.join(class_folder, image_name)
                shutil.copy(image_path, output_path)
                total_copied += 1
                print(f"Copied image: {output_path}")
            else:
                print(f"Image file not found: {image_path}")
    print(f"Total number of files copied: {total_copied}")

def display_images(selected_images, image_folder, class_names):
    plt.figure(figsize=(15, 15))
    for class_id, images in selected_images.items():
        for image_name in images:
            image_path = os.path.join(image_folder, image_name)
            if os.path.isfile(image_path):
                img = Image.open(image_path)
                plt.imshow(img)
                plt.title(class_names[int(class_id)])
                plt.axis('off')
                plt.show()

def main():
    # Set the paths to your annotation files and image folder
    txt_folder = "/home/monika/Documents/jae_beca/Conexion-BCB/to send/mosquito_dataset_v1/labels"  # Replace with the path to your folder containing YOLO txt files
    image_folder = "/home/monika/Documents/jae_beca/Conexion-BCB/to send/mosquito_dataset_v1/images"  # Replace with the path to your folder containing images
    output_folder = "/home/monika/Documents/jae_beca/Conexion-BCB/mozaics"  # Replace with the path to your output folder
    class_names = ["aegypti", "japonicus", "koreicus"]  # Replace with your actual class names

    # Load annotations
    annotations = load_annotations(txt_folder)

    # Select images
    num_classes = len(class_names)
    total_images = 25
    selected_images = select_images(annotations, total_images, num_classes)

    # Copy images to class folders
    copy_images(selected_images, image_folder, output_folder, class_names)

    # Display images with class names
    display_images(selected_images, image_folder, class_names)

if __name__ == "__main__":
    main()