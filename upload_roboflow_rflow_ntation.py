# Script for uplading images to Roboflow by using Roboflow API
# reads the CSV with the roboflow notation
# Installation:
# pip install roboflow
# first prepare csv file in Tensorflow Object detection notation:
# using script transform_csv_to_rbflow.py
# check few bounding boxes
# using script
# draw_bbox_rbfl.py
# mosquitoes_computer_vision

# Imports
import os
from pathlib import Path
import requests
import pandas as pd
from roboflow import Roboflow
import argparse

"""
Function for upladong images and annotations into Roboflow account

Parameters:
- images_folder (str): path to the folder containing images
- labels_df (dataframe): labels_df containing labels
 in Tensorflow Object Detection notation

""" 

def upload_to_roboflow(images_folder, labels_df):

    # Counters for successfully uploaded images and labes
    images_uploaded_counter = 0
    labels_uploaded_counter = 0

    # Number of total amount of images and labels in the folders
    total_images = os.listdir(images_folder)
    total_images_number = len(total_images)
    total_labels = len(labels_df)

    # Loop through images_folder
    for image_name in total_images:

        image_id = os.path.splitext(image_name)[0]
        # label_name = image_id + ".txt"
        
        img_path = os.path.join(images_folder, image_name)
     
        image_annotations = labels_df[labels_df['filename'] == image_name]

        # Check if label filse exists
        if not image_annotations.empty:

            # Create a temporary CSV file for this image annotations

            temp_csv_file = f"{image_id}.csv"
            temp_csv_file_path = os.path.join(temp_folder, temp_csv_file)
            image_annotations.to_csv(temp_csv_file_path, index = False)
            #print(image_annotations.head())

            try:
                # Upload the image and label to Roboflow

                print(f"Attempting to upload {image_name} with annotations...")

                # Upload the image and label to Roboflow

                response = project.single_upload(image_path = img_path, 
                                                    annotation_path = temp_csv_file_path,
                                                    num_retry_uploads = 3
                                                    )
                print(f"Response for {image_name}: {response}")
                # upload_ret = project.single_upload(
                #         image_path = '%s/%s' %(_mediaRoot, filename),
                #         annotation_path = './tmpFile.csv',
                #         num_retry_uploads = 3
                #     )
                #     if 'success' not in upload_ret['image'] or 'success' not in upload_ret['annotation']:
                #         print('+++ Error %d %s' %(i, upload_ret))
                #     time.sleep(0.01)


                if response.status_code == 200:
                    images_uploaded_counter += 1
                    labels_uploaded_counter += 1

                    print(f"Uploaded: {image_name} with label {temp_csv_file}, status: {response.status_code}")
                else:
                    print(f"Failed to upload {image_name} with label {temp_csv_file}, status: {response.status_code}")


            except Exception as e:
                print(f'Unable to process file: {image_name}!')
                print(f'Exception: {e}!')



            
            # Remove the temporary csv file
            os.remove(temp_csv_file_path)

        else:

            try:
                # upload image without annotations
                #response = project.upload(img_path)
                response = project.single_upload(image_path = img_path,
                                                    num_retry_uploads = 3
                                                    )


                if response.status_code == 200:
                    images_uploaded_counter += 1
                    print(f"Uploaded: {image_name} as image wiithout label, status: {response.status_code}")
                else:
                    print(f"Failed to upload {image_name} as image without label, status: {response.status_code}")
            
            except Exception as e:
                print(f'Unable to process file: {image_name}!')
                print(f'Exception: {e}!')


    # Print summary of uploads
    print(f"Total images: {total_images_number}, total images uploaded: {images_uploaded_counter}")
    print(f"Total labels: {total_labels}, total labels uploaded: {labels_uploaded_counter}")
    
# Initialization of Roboflow with APi key
rf = Roboflow(api_key="apikey_here")

# Connetion to Roboflow workspace 
workspace = rf.workspace("workspace_name_here")

# Connection to Roboflow project
project = workspace.project("project_name_here")




if __name__ == "__main__":

    # Images and labels folder paths:

    #  japonicus 528 images
    # paths from command line
    parser = argparse.ArgumentParser()

    parser.add_argument(
    "images_folder",
    help="Path to images_folder",
    )
    parser.add_argument(
    "csv_file_folder",
    help="Path to csv file folder",
    )
    parser.add_argument(
    "temp_folder",
    help="Path to temporary folder",
    )
    args = parser.parse_args()

    images_folder = args.images_folder.rstrip("/") + "/"

    csv_file_folder = args.csv_file_folder.rstrip("/") + "/"

    csv_file = "reritja_tensorflow_notation.csv" 
    csv_file_path = os.path.join(csv_file_folder, csv_file)

    temp_folder = args.temp_folder.rstrip("/") + "/"

    # loading the CSV with annotations to dataframe
    results_csv_file = Path(csv_file_path)
    if results_csv_file.is_file():
        labels_df = pd.read_csv(csv_file_path)
        # print(labels_df.head())

    upload_to_roboflow(images_folder, labels_df)