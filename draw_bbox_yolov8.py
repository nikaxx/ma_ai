# This script loads the image, reads the txt file 
# with bounding boxes in YOLOv8 notation
# https://docs.ultralytics.com/yolov5/tutorials/train_custom_data/#21-create-datasetyaml 
# 2.2 Create Labels (I know it is YOLOv5 not YOLOv8, but the labels format is the same and it is better explained here)
# extracts bounding box coordinates, draws bounding boxes on the image.
#TODO fix it to work according to the colab,  it is not working now

# Imports
import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import argparse

# pip install opencv-python-headless pandas

# Draw bounding boxes function
"""
Visualize_bounding_boxes on an image

Args:
- image_path (str): Path to the image file
- boxes (list of tuples): list of bounding boxes coordinates
in the form x_tl, y_tl, x_br, y_br (x top left, y top left, x bottom right, y bottom right)
"""
def visualize_bounding_box(image_path, boxes):

    # Load the image
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    image_name = os.path.basename(image_path)

    # Get the real height and width of the original image
    original_height, original_width, _ = img.shape

    print(f"Original image {image_name} dimensions - Height: {original_height}, Width: {original_width}")
    
    # Create a figure and axis to plot the image
    fig, ax = plt.subplots(1)
    ax.imshow(img_rgb)

    # Iterate over the boxs and add them to the plot
    for (x_tl, y_tl, x_br, y_br) in boxes:
        bbox_width = x_br - x_tl
        bbox_height = y_br - y_tl
        rect = patches.Rectangle((x_tl, y_tl), bbox_width, bbox_height, linewidth = 2, edgecolor = "r", facecolor = "none")
        ax.add_patch(rect)
    # Show the plot
    plt.show()


"""
Loads bounding boxes from a CSV file.
One image can have multiple bounding boxes

Args:
- datafreame (): dataframe created from csv file

Returns:
- dict: dictionary mapping image filenames to a list of bounding boxes.

"""
def load_bounding_boxes(label_dataframe):

    # Initialise a dictionary to hold bounding boxes
    bbox_dict = {} 

    # Group data by the filename and create a list 
    # of bounding boxes for each image
    for _, row in label_dataframe.iterrows():
        filename = row["fName"]
        x_tl, y_tl, x_br, y_br = row["x_tl"], row["y_tl"],row["x_br"],row["y_br"]

        if filename not in bbox_dict:
            bbox_dict[filename] = []

        bbox_dict[filename].append((x_tl, y_tl, x_br, y_br))

    return bbox_dict

if __name__ == "__main__":

    # paths from command line
    parser = argparse.ArgumentParser()
    parser.add_argument(
    "root_dataset",
    help="Path to dataset folder (must contain an 'images' subfolder)",
    )
    parser.add_argument(
    "csv_file_path",
    help="Path to the CSV file containing bounding box annotations",
    )
    args = parser.parse_args()
    
    # Path to dataset
    root_dataset = args.root_dataset.rstrip("/") + "/"

    # Path to images
    #root_images = root_dataset + "images/"
    root_images = root_dataset + ""
    #original_image_name = "00c62160-0d12-40e5-a27e-a70e8a4f919d.jpg"
    # image_path = os.path.join(root_images, original_image_name)

    all_images = os.listdir(root_images)
    print(f"Total images: {len(all_images)}")

    csv_file_path = args.csv_file_path.rstrip("/") + "/"
    csv_file = "koreicus.csv"  
    csv_file_path = os.path.join(csv_file_path, csv_file)

    # Setting a limit for the number of images to display
    max_images_to_display = 5
    displayed_images = 0

    # Change the limit to None if all the images have to be displayed 
    #max_images_to_display = None
    


    
    output_image_name = "output_image.jpg"  
    output_image_path = os.path.join(root_dataset, output_image_name)


    # Iterate over images in the folder and display them
    # with bounding boxes corresponding to the images 
    # from infromation in csv
    for image_filename in all_images:
        try:
            image_path = os.path.join(root_images, image_filename)
            # Checking if it is a file
            if os.path.isfile(image_path):
                # Check if the image has bounding boxes in the csv
                if image_filename in bounding_boxes:
                    visualize_bounding_box(image_path, bounding_boxes[image_filename])
                displayed_images += 1


            # Break if we have displayed the desired amount of images
            if max_images_to_display is not None and displayed_images >= max_images_to_display:
                break
        
        except Exception as e:
            print(f'Unable to visualise image: {image_filename}!')
            print(f'Exception: {e}!')

    print(f'Correctly visualised: {displayed_images} images and labels from {len(all_images)} images')




