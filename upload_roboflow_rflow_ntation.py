# Script for uplading images to Roboflow by using Roboflow API
# reads the CSV with the roboflow notation
# Installation:
# pip install roboflow

# mosquitoes_computer_vision

# Imports
import os
import requests
from roboflow import Roboflow

"""
Function for upladong images and annotations into Roboflow account

Parameters:
- images_folder (str): path to the folder containing images
- labels_folder (str): path to the folder containing labels in YOLOv8 notation

""" 

def upload_to_roboflow(images_folder, labels_folder):

    # Counters for successfully uploaded images and labes
    images_uploaded_counter = 0
    labels_uploaded_counter = 0

    # Number of total amount of images and labels in the folders
    total_images = os.listdir(images_folder)
    total_labels = os.listdir(labels_folder)

    # Loop through images_folder
    for image_name in os.listdir(images_folder):

        #if image_name.endswith(".jpg") or image_name.endswith(".png"):
        
        image_id = os.path.splitext(image_name)[0]
        label_name = image_id + ".txt"
        
        image_path = os.path.join(images_folder, image_name)
        label_path = os.path.join(labels_folder, label_name)

        # Check if label filse exists
        if (os.path.exists(label_path)):

            # Upload the image and label to Roboflow
            response = project.upload(image_path, label_path)
        
            if response.status_code == 200:
                images_uploaded_counter += 1
                labels_uploaded_counter += 1

                print(f"Uploaded: {image_name} with label {label_name}, status: {response.status_code}")
            else:
                print(f"Failed to upload {image_name} with label {label_name}, status: {response.status_code}")

        else:
            # upload images that has no labels associated
            response = project.upload(image_path)
         
            if response.status_code == 200:
                images_uploaded_counter += 1
                print(f"Uploaded: {image_name} as image wiithout label, status: {response.status_code}")
            else:
                print(f"Failed to upload {image_name} as image without label, status: {response.status_code}")

    # Print summary of uploads
    print(f"Total images: {total_images}, total images uploaded: {images_uploaded_counter}")
    print(f"Total labels: {total_labels}, total labels uploaded: {labels_uploaded_counter}")
    
# Initialization of Roboflow with APi key
rf = Roboflow(api_key="wgSm3aJ793ar7xHiB9EH")

# Connetion to Roboflow workspace 
workspace = rf.workspace("mosquitoalert")

# Connection to Roboflow project
project = workspace.project("mosquitoes_computer_vision")


if __name__ == "__main__":

    # Images and labels folder paths:

    # starts with koreicus 197 images

    images_folder = "/home/monika/datasets_not_sync/datasets_for_manipulations/dataset_for_David/images_folder/images_koreicus/"
    labels_folder = "/home/monika/datasets_not_sync/datasets_for_manipulations/dataset_for_David/labels_folder/labels_koreicus/"

    upload_to_roboflow(images_folder, labels_folder)