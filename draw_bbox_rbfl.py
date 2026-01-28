# This script loads the image, reads the CSV with the roboflow notation
# file to find the row with the matching image name, 
# extracts bounding box coordinates, draws bounding boxes on the image.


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
        filename = row["filename"]
        x_tl, y_tl, x_br, y_br = row["xmin"], row["ymin"],row["xmax"],row["ymax"]

        if filename not in bbox_dict:
            bbox_dict[filename] = []

        bbox_dict[filename].append((x_tl, y_tl, x_br, y_br))

    return bbox_dict

if __name__ == "__main__":

    # Path to dataset
    # paths from command line
    parser = argparse.ArgumentParser()
    parser.add_argument(
    "root_dataset",
    help="Path to dataset folder (must contain an 'images' subfolder)",
    )
    parser.add_argument(
    "csv_file_path",
    help="Path to the CSV file with annotations",
    )
    args = parser.parse_args()
    # path to dataset
    root_dataset = args.root_dataset.rstrip("/") + "/"


    # Path to images
    #root_images = root_dataset + "images/"
    root_images = root_dataset + ""
    #original_image_name = "00c62160-0d12-40e5-a27e-a70e8a4f919d.jpg"
    # image_path = os.path.join(root_images, original_image_name)

    all_images = os.listdir(root_images)
    print(f"Total images: {len(all_images)}")

    csv_file_path = args.csv_file_path.rstrip("/") + "/"

    csv_file = "_2023_tensorflow_notation.csv" 
    #csv_file = "e5d43874-dfdd-4ad3-b944-016e21ebc8c0.csv" 
    
    csv_file_path = os.path.join(csv_file_path, csv_file)

    # Setting a limit for the number of images to display
    max_images_to_display = 5
    displayed_images = 0

    # Change the limit to None if all the images have to be displayed 
    #max_images_to_display = None
    
    # loading the CSV with annotations to dataframe
    results_csv_file = Path(csv_file_path)
    if results_csv_file.is_file():
        labels_df = pd.read_csv(csv_file_path)
        print(labels_df.head())

#                                    filename  width  height     class  xmin  ymin  xmax  ymax
# 0  00c62160-0d12-40e5-a27e-a70e8a4f919d.jpg    729    1500  koreicus    98   603   680  1140
# 1  0225ba38-55cf-4d4b-a417-8a6e278af61f.jpg    768    1024  koreicus   334   470   412   559
# 2  02aa87df-7c9c-41b4-92db-de44b8864930.jpg   1024    1365  koreicus   337  1002   628  1212
# 3  04d8e86f-01d9-41d5-828f-6650c013cdf8.jpg   1800    4000  koreicus   639  1843   927  2164
# 4  04e05fca-7562-4841-873c-19bf2e09c5c7.jpg    720    1600  koreicus    91   461   450   89


        
        columns = labels_df.columns.tolist()
        #print the head of the csv file with labels
        print(f"Columns in the CSV file: {columns}")

# Columns in the CSV file: ['filename', 'width', 'height', 'class', 'xmin', 'ymin', 'xmax', 'ymax']
        
    
    output_image_name = "output_image.jpg"  
    output_image_path = os.path.join(root_dataset, output_image_name)

    # Load bounding boxes from the csv file
    bounding_boxes = load_bounding_boxes(labels_df)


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




