"""
This script visualizes bounding boxes on images from a specified directory.
It processes bounding boxes in the format (x_tl, y_tl, x_br, y_br) where:
- x_tl: x-coordinate of the top-left corner
- y_tl: y-coordinate of the top-left corner
- x_br: x-coordinate of the bottom-right corner
- y_br: y-coordinate of the bottom-right corner

Usage:
1. Set the `root_images` variable to the path of the folder containing the images you want to visualize.
2. Set the `labels_df` variable to the DataFrame containing the bounding box information.
3. Run the script.

The script will:
- Iterate through all images in the specified directory.
- Check for the presence of bounding boxes for each image.
- Visualize the images with the bounding boxes using Matplotlib.
"""

import os
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
import argparse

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

    # Iterate over the boxes and add them to the plot
    for (x_tl, y_tl, x_br, y_br) in boxes:
        bbox_width = x_br - x_tl
        bbox_height = y_br - y_tl
        rect = patches.Rectangle((x_tl, y_tl), bbox_width, bbox_height, linewidth=2, edgecolor="r", facecolor="none")
        ax.add_patch(rect)

    # Show the plot
    plt.show()

"""
Loads bounding boxes from a CSV file.
One image can have multiple bounding boxes

Args:
- dataframe (): dataframe created from csv file

Returns:
- dict: dictionary mapping image filenames to a list of bounding boxes.
"""
def load_bounding_boxes(label_dataframe):
    # Initialise a dictionary to hold bounding boxes
    bbox_dict = {} 

    # Group data by the filename and create a list 
    # of bounding boxes for each image
    for _, row in label_dataframe.iterrows():
        filename = row["img_fName"]
        x_tl, y_tl, x_br, y_br = row["bbx_xtl"], row["bbx_ytl"], row["bbx_xbr"], row["bbx_ybr"]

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
    args = parser.parse_args()
    # path to dataset
    root_dataset = args.root_dataset.rstrip("/") + "/"
 
    # Path to images
    root_images = root_dataset + "images/"

    # Load the CSV file into a DataFrame
    csv_file = root_dataset + "labels/annotations.csv"
    labels_df = pd.read_csv(csv_file)

    # Load bounding boxes from the DataFrame
    bounding_boxes = load_bounding_boxes(labels_df)

    # Iterate over images in the folder and display them with bounding boxes
    all_images = os.listdir(root_images)
    displayed_images = 0
    max_images_to_display = 10  # Set the maximum number of images to display

    for image_filename in all_images:
        try:
            image_path = os.path.join(root_images, image_filename)
            # Checking if it is a file
            if os.path.isfile(image_path):
                # Check if the image has bounding boxes in the DataFrame
                if image_filename in bounding_boxes:
                    print(f"Displaying image: {image_filename}")
                    visualize_bounding_box(image_path, bounding_boxes[image_filename])
                    displayed_images += 1
                else:
                    print(f"No bounding boxes found for image: {image_filename}")

            # Break if we have displayed the desired amount of images
            if max_images_to_display is not None and displayed_images >= max_images_to_display:
                break

        except Exception as e:
            print(f'Unable to visualize image: {image_filename}!')
            print(f'Exception: {e}!')

    print(f'Correctly visualized: {displayed_images} images and labels from {len(all_images)} images')

