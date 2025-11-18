"""
This script generates confusion matrix visualisations and classification metrics
for a YOLOv5 multi-class mosquito detection model.

Inputs:
    - A folder containing a CSV file with prediction results.
    - The CSV file must include the columns:
        'entomologist_read'      (ground truth labels)
        'predicted_class'        (model predictions)

Outputs:
    - Confusion matrix (printed)
    - Accuracy, precision, recall, and F1-score
    - Matplotlib and Seaborn visualisations of the confusion matrix

Note:
    Update 'csv_root_dataset' to the folder containing your CSV file,
    or pass the path as a parameter if you added argument parsing.
"""

import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from pathlib import Path
import os
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

# path to csv
parser = argparse.ArgumentParser()
parser.add_argument("csv_root_dataset", help="Path to folder containing the results CSV")
args = parser.parse_args()
csv_root_dataset = args.csv_root_dataset

# path to csv file with list of all desired images
# checking if the file exists
csv_file_name = "results_yolov5_exp28.csv"

#'classes': ['insect', 'not-insect'],
isInsect_labels = {
    1: "insect",
    0: "not-insect"
}

class_labels = {
    0: "aegypti",
    1: "albopictus",
    2: "anopheles",
    3: "culex",
    4: "culiseta",
    5: "japonicus-koreicus",
    6: "other_species",
    7: "xblurred",
    -1:  "off_topic"
}

# loading prodTest1.csv to dataframe
my_csv_file_path = os.path.join(csv_root_dataset, csv_file_name)
my_csv_file = Path(my_csv_file_path)
if my_csv_file.is_file():
    results_df = pd.read_csv(my_csv_file_path)
    #print(results_df.head())
    actualValue = results_df['entomologist_read'].values # y_test
    predictedValue = results_df['predicted_class'].values # y_test_prediction

    class_labels = [0, 1, 2, 3, 4, 5, 6, 7, -1]
    #class_labels = ['0', '1', '2', '3', '4', '5', '6', '7', '-1']
    conf_matrix = confusion_matrix(actualValue, predictedValue, labels = class_labels)
    print(conf_matrix)

    acc_score = accuracy_score(actualValue, predictedValue).round(4)
    print(f'Accuracy score: {acc_score:.2f}')

    precision = precision_score(actualValue, predictedValue, average=None)
    print(f'Precision:  {precision}')

    recall = recall_score(actualValue, predictedValue, average=None)
    print(f'Recall: {recall}')

    f1score = f1_score(actualValue, predictedValue, average=None)
    print(f'F1 score: {f1score}')



    # Change figure size and increase dpi for better resolution
    plt.figure(figsize=(10,10), dpi=100)
    # Scale up the size of all text
    sns.set(font_scale = 0.7)

    # Plot Confusion Matrix using Seaborn heatmap()
    # Parameters:
    # first param - confusion matrix in array format   
    # annot = True: show the numbers in each heatmap cell
    # fmt = 'd': show numbers as integers. 
    ax = sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')

    display_labels=['aegypti', 'albopictus', 'anopheles', 'culex', 'culiseta', 'jap-kor', 'other_spec', 'blurred', 'off_topic']

    # set x-axis label and ticks. 
    ax.set_xlabel("Predicted class", fontsize=14, labelpad=20)
    ax.xaxis.set_ticklabels(display_labels)

    # set y-axis label and ticks
    ax.set_ylabel("Actual class", fontsize=14, labelpad=20)
    ax.yaxis.set_ticklabels(display_labels)

    # set plot title
    ax.set_title("Confusion Matrix for the yolov5 detection and classification model", fontsize=14, pad=20)


    plt.show()