# This script loads the image, reads the CSV file to find the row with 
# the matching image name, 
# extracts bounding box coordinates, draws bounding boxes on the image, 
# and saves the result as a new image with the bounding boxes.


# Set-up environment and imports
import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw
from pathlib import Path

# pip install opencv-python-headless pandas

# Function to draw bounding boxes on the image
def draw_bounding_boxes(image, coordinates):
    top, left, bottom, right = coordinates
    # cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)  # Green bounding boxes
    cv2.rectangle(image, (left, top), (right, bottom), (255, 0, 0), 2)  # Blue bounding boxes


# Load the CSV file
def load_csv(csv_file):
    df = pd.read_csv(csv_file)
    return df

# draw images function
def visualize_bounding_box(image_path, csv_file, output_image_path):
    # Load the image
    image = cv2.imread(image_path)

     # Get the real height and width of the original image
    original_height, original_width, _ = image.shape

    print(f"Original Image Dimensions - Height: {original_height}, Width: {original_width}")
    
    # Load the CSV file
    df = load_csv(csv_file)

    # Find the row with the image name
    image_name = image_path.split('/')[-1]  # Extract the image name from the path
    rows = df[df['img_fName'] == image_name]

    if not rows.empty:
        for idx, row in rows.iterrows():

            # Extract bounding box coordinates
            coordinates = row[['bbx_xtl', 'bbx_ytl', 'bbx_xbr', 'bbx_ybr']].values.tolist()

            # Print bounding box coordinates
            box_number = 1  # Initialize box number
            print("Bounding Box Coordinates:")
            top, left, bottom, right = coordinates
            print(f"Box {box_number}: Top: {top}, Left: {left}, Bottom: {bottom}, Right: {right}")


            # Draw bounding boxes on the image
            draw_bounding_boxes(image, coordinates)

            # Increment box number
            box_number += 1

        # Resize the image for display
        display_image = cv2.resize(image, (600, 800))  # You can adjust the dimensions as needed

        # Display the resized image with bounding boxes
        cv2.imshow('Image', display_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # Save the image with bounding boxes
        cv2.imwrite(output_image_path, image)
        print(f"Bounding boxes drawn and saved to {output_image_path}")
    else:
        print(f"Image name not found in the CSV file.")



if __name__ == "__main__":

    # path to dataset
    root_dataset = "/home/monika/datasets_not_sync/datasets_originalv2/dataset_for_David/images_folder/images_koreicus/"

    #path to images
    #root_images = root_dataset + "images/"
    root_images = root_dataset + "/"
    #original_image_name = "00c62160-0d12-40e5-a27e-a70e8a4f919d.jpg"
    # image_path = os.path.join(root_images, original_image_name)

    all_images = os.listdir(root_images)
    print(f"Total images: {len(all_images)}")

    

    csv_file_path = "/home/monika/datasets_not_sync/datasets_originalv2/dataset_for_David/csvs/"
    csv_file = "koreicus.csv"  # Replace with the path to your CSV file
    csv_file_path = os.path.join(csv_file_path, csv_file)

    # loading the CSV with annotations to dataframe
    results_csv_file = Path(csv_file_path)
    if results_csv_file.is_file():
        labels_df = pd.read_csv(csv_file_path)
        print(labels_df.head())
        
        columns = labels_df.columns.tolist()
        #print the head of the csv file with labels
        print(f"Coulmns in the CSV file: {columns}")
    

    output_image_name = "output_image.jpg"  # Replace with the desired output image path
    output_image_path = os.path.join(root_dataset, output_image_name)



    #visualize_bounding_box(image_path, csv_file_path, output_image_path)
