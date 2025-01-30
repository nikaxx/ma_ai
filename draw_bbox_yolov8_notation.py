"""
This script visualizes bounding boxes in YOLOv8 notation on random images from a specified directory.
It processes common image formats such as .jpg, .jpeg, and .png.

Usage:
1. Set the `image_folder` variable to the path of the folder containing the images you want to visualize.
2. Set the `label_folder` variable to the path of the folder containing the corresponding YOLOv8 annotation files.
3. Run the script.

The script will:
- Randomly select a specified number of images from the input directory.
- Read the corresponding YOLOv8 annotation files for bounding box information.
- Visualize the images with the bounding boxes using OpenCV.
"""

import os
import random
import cv2

def read_bounding_boxes(label_path):
    bounding_boxes = []
    with open(label_path, 'r') as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) == 5:
                class_id, x_center, y_center, width, height = map(float, parts)
                bounding_boxes.append((class_id, x_center, y_center, width, height))
    return bounding_boxes

def visualize_bounding_box(image_path, bounding_boxes, max_width=800, max_height=600):
    image = cv2.imread(image_path)
    height, width, _ = image.shape

    # Resize the image if it's too large
    if width > max_width or height > max_height:
        scaling_factor = min(max_width / width, max_height / height)
        new_width = int(width * scaling_factor)
        new_height = int(height * scaling_factor)
        image = cv2.resize(image, (new_width, new_height))

    for bbox in bounding_boxes:
        class_id, x_center, y_center, w, h = bbox
        x_center *= new_width
        y_center *= new_height
        w *= new_width
        h *= new_height

        x1 = int(x_center - w / 2)
        y1 = int(y_center - h / 2)
        x2 = int(x_center + w / 2)
        y2 = int(y_center + h / 2)

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, str(int(class_id)), (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow('Image with Bounding Boxes', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def visualize_random_images_with_bboxes(image_folder, label_folder, num_images=3):
    all_images = os.listdir(image_folder)
    selected_images = random.sample(all_images, num_images)

    for image_filename in selected_images:
        try:
            image_path = os.path.join(image_folder, image_filename)
            label_filename = os.path.splitext(image_filename)[0] + '.txt'
            label_path = os.path.join(label_folder, label_filename)

            if os.path.isfile(image_path) and os.path.isfile(label_path):
                bounding_boxes = read_bounding_boxes(label_path)
                visualize_bounding_box(image_path, bounding_boxes)
            else:
                print(f"Image or label file not found for {image_filename}")

        except Exception as e:
            print(f'Unable to visualize image: {image_filename}!')
            print(f'Exception: {e}!')

# Example usage
image_folder = "/home/monika/Documents/jae_beca/Conexion-BCB/datasets/mosquito_dataset_v1/images/"
label_folder = "/home/monika/Documents/jae_beca/Conexion-BCB/datasets/mosquito_dataset_v1/labels/"
visualize_random_images_with_bboxes(image_folder, label_folder, num_images=10
                                    
                                    )