# Usage:
#   python labels_statistics.py /path/to/annotations.csv [--txt-folder /path/to/txts] [--class-column COLUMN]
# Description:
#   Reads a CSV of annotations and prints per-class counts. Optionally scans a folder
#   of YOLO .txt files to count class IDs. No hardcoded paths; supply files/folders via CLI.

import os
import csv
from collections import defaultdict
import argparse

def summarize_annotations_from_csv(csv_file, class_column_name):
    """
    Summarize class counts and total count from a CSV file.
    """
    class_counts = defaultdict(int)
    total_count = 0

    with open(csv_file, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            class_name = row[class_column_name]
            class_counts[class_name] += 1
            total_count += 1

    return class_counts, total_count

def summarize_annotations_from_txt(txt_folder):
    """
    Summarize class counts and total count from YOLO txt files.
    """
    class_counts = defaultdict(int)
    total_count = 0

    for filename in os.listdir(txt_folder):
        if filename.endswith(".txt"):
            with open(os.path.join(txt_folder, filename), 'r') as file:
                for line in file:
                    parts = line.strip().split()
                    if len(parts) > 0:
                        class_id = parts[0]  # Assuming the first column is the class ID
                        class_counts[class_id] += 1
                        total_count += 1

    return class_counts, total_count

def print_summary(class_counts, total_count):
    """
    Print a summary of class counts and the total count.
    """
    print("Class Summary:")
    for class_name in sorted(class_counts):
        print(f"{class_name}: {class_counts[class_name]}")
    print(f"Total: {total_count}")

def main():
    # Set the paths to your annotation files


    parser = argparse.ArgumentParser()
    parser.add_argument(
    "csv_file",
    help="Path to dataset csv_file",
    )
    args = parser.parse_args()

    # paths from command line
    csv_file = args.csv_file.rstrip("/") + "/"
    class_column_name = "aimaClass"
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