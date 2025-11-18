"""
This script loads classification results from a CSV file and generates
confusion matrix visualisations for a binary 'isInsect' classifier.

Inputs:
    - A folder containing a CSV file with prediction results.
    - The CSV file must include the columns:
        'isInsect_groundTruth' and 'predicted_class'

Outputs:
    - Printed confusion matrix values and accuracy score
    - Matplotlib and Seaborn visualisation of the confusion matrix

Note:
    Update 'csv_root_dataset' to the folder containing your CSV file,
    or pass it as a parameter if you modified the script accordingly.
"""

import pandas as pd
from sklearn.metrics import confusion_matrix
import numpy as np
from pathlib import Path
import os
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import seaborn as sns
import argparse

# path to csv
parser = argparse.ArgumentParser()
parser.add_argument("csv_root_dataset", help="Path to folder containing the CSV")
args = parser.parse_args()
csv_root_dataset = args.csv_root_dataset

# path to csv file with list of all desired images
# checking if the file exists
csv_file_name = "resultsIsInsect.csv"

#'classes': ['insect', 'not-insect'],
isInsect_labels = {
    1: "insect",
    0: "not-insect"
}

# loading prodTest1.csv to dataframe
my_csv_file_path = os.path.join(csv_root_dataset, csv_file_name)
my_csv_file = Path(my_csv_file_path)
if my_csv_file.is_file():
    results_df = pd.read_csv(my_csv_file_path)
    #print(results_df.head())
    actualValue = results_df['isInsect_groundTruth'].values # y_test
    predictedValue = results_df['predicted_class'].values # y_test_prediction

    conf_matrix = confusion_matrix(actualValue, predictedValue)
    print(conf_matrix)

    true_neg, false_pos, false_neg, true_pos = conf_matrix.ravel()

    print(f'true negative: {true_neg}, false positive: {false_pos}, false negative: {false_neg}, true positive: {true_pos}')

    acc_score = accuracy_score(actualValue, predictedValue).round(4)
    print(acc_score)

    # Change figure size and increase dpi for better resolution
    # and get reference to axes object
    fig, ax = plt.subplots(figsize=(8,6), dpi=100)

    # initialize using the raw 2D confusion matrix 
    # and output labels (in our case, it's 0 and 1)
    display = ConfusionMatrixDisplay(conf_matrix)
    #display = ConfusionMatrixDisplay(conf_matrix, display_labels=model.classes_)

    # set the plot title using the axes object
    ax.set(title='Confusion Matrix for the IsInsect Detection Model')

    # show the plot. 
    # Pass the parameter ax to show customizations (ex. title) 
    display.plot(ax=ax)
    plt.show()

    # Change figure size and increase dpi for better resolution
    plt.figure(figsize=(8,6), dpi=100)
    # Scale up the size of all text
    sns.set(font_scale = 1.1)

    # Plot Confusion Matrix using Seaborn heatmap()
    # Parameters:
    # first param - confusion matrix in array format   
    # annot = True: show the numbers in each heatmap cell
    # fmt = 'd': show numbers as integers. 
    ax = sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')

    display_labels=['not-insect', 'insect']

    # set x-axis label and ticks. 
    ax.set_xlabel("Predicted class", fontsize=14, labelpad=20)
    ax.xaxis.set_ticklabels(display_labels)

    # set y-axis label and ticks
    ax.set_ylabel("Actual class", fontsize=14, labelpad=20)
    ax.yaxis.set_ticklabels(display_labels)

    # set plot title
    ax.set_title("Confusion Matrix for the isInsect Detection Model", fontsize=14, pad=20)

    plt.show()