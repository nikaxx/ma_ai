# Script for calculate IoU and 
# F1 macro average score 
# and to check metrics and create confusion matrics
# Model trained for the AICrowd challenge
# baseline yolov5

# import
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

    actualValue = results_df['entomologist_read'].values # y_test
    predictedValue = results_df['predicted_class'].values # y_test_prediction

    class_labels = [0, 1, 2, 3, 4, 5, 6, 7, -1]
    #class_labels = ['0', '1', '2', '3', '4', '5', '6', '7', '-1']

    # Change figure size and increase dpi for better resolution
    fig, axs = plt.subplots(1, 3, figsize=(15,5), dpi=100)

    # set plot title
    fig.suptitle("Confusion Matrix for the yolov5 detection and classification model", fontsize=14)

    # Scale up the size of all text
    sns.set(font_scale = 0.7)

    display_labels=['off_topic', 'aegypti', 'albopictus', 'anopheles', 'culex', 'culiseta', 'jap-kor', 'other_spec', 'blurred']

    for axi, norm in zip(axs, [None, 'true', 'pred']):
                               
        conf_matrix = confusion_matrix(actualValue, predictedValue, labels = class_labels, normalize = norm)
        print(conf_matrix)

        acc_score = accuracy_score(actualValue, predictedValue).round(4)
        print(f'Accuracy score: {acc_score}')

        ConfusionMatrixDisplay.from_predictions(
            actualValue,
            predictedValue,
            display_labels = display_labels,
            normalize = norm,
            ax = axi,
            cmap = 'GnBu',
            xticks_rotation = 90,
            colorbar = False
        )

    plt.tight_layout()
    plt.show()