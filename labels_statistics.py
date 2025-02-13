"""
This script summarizes the number of instances for each class from annotation files.
It can handle annotations in both CSV and YOLO text file formats (YOLOv8 or YOLOv5).

Usage:
1. Set the `csv_file` variable to the path of the CSV file containing the annotations.
2. Set the `class_column_name` variable to the name of the column containing the class names in the CSV file.
3. Set the `txt_folder` variable to the path of the folder containing the YOLO text files.
4. Run the script.

The script will:
- Summarize the number of instances for each class from the CSV file.
- Summarize the number of instances for each class from the YOLO text files.
- Print the summary of each class and the total number of instances.
"""

import os
import csv
from collections import defaultdict

def summarize_annotations_from_csv(csv_file, class_column_name):
    class_counts = defaultdict(int)
    total_count = 0

    with open(csv_file, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            class_name = row[class_column_name]
            class_counts[class_name] += 1
            total_count += 1

    return class_counts, total_count

def summarize_annotations_from_txt(folder):
    class_counts = defaultdict(int)
    total_count = 0

    for filename in os.listdir(folder):
        if filename.endswith(".txt"):
            with open(os.path.join(folder, filename), 'r') as file:
                for line in file:
                    parts = line.strip().split()
                    if len(parts) == 5:  # YOLO format
                        class_id = parts[0]
                        class_counts[class_id] += 1
                        total_count += 1

    return class_counts, total_count

def print_summary(class_counts, total_count):
    print("Class Summary:")
    for class_name in sorted(class_counts):
        print(f"{class_name}: {class_counts[class_name]}")
    print(f"Total: {total_count}")

def main():
    # Set the paths to your annotation files
    csv_file = "/home/monika/Documents/Zenodo/to send/mosquito_dataset_ai_v1/labels/annotations.csv"  # Replace with the path to your CSV file
    class_column_name = "class_label"  # Replace with the name of the column containing the class names
    txt_folder = "/path/to/txt_annotations"  # Replace with the path to your folder containing YOLO txt files

    # Summarize annotations from CSV
    if os.path.exists(csv_file):
        class_counts, total_count = summarize_annotations_from_csv(csv_file, class_column_name)
        print("CSV Annotations Summary:")
        print_summary(class_counts, total_count)

    # Summarize annotations from YOLO txt files
    if os.path.exists(txt_folder):
        class_counts, total_count = summarize_annotations_from_txt(txt_folder)
        print("YOLO TXT Annotations Summary:")
        print_summary(class_counts, total_count)

if __name__ == "__main__":
    main()