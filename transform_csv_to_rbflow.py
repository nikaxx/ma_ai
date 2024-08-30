# This script reads the CSV file from Mosquito Alert 
# and transform it to the Roboflow desired format
# which is the Tensorflow Object Detection CSV
# https://roboflow.com/formats/tensorflow-object-detection-csv


# Imports
import os
import pandas as pd
from pathlib import Path


if __name__ == "__main__":

    # Path to csv file from Mosquito Alert

    root_csv_file_path = "/home/monika/datasets_not_sync/datasets_for_manipulations/dataset_for_David/csvs/"
    input_csv_file_name = "koreicus.csv" 
    input_csv_file_path = os.path.join(root_csv_file_path, input_csv_file_name)
    
    # loading the CSV with annotations to dataframe
    input_csv_file = Path(input_csv_file_path)
    if input_csv_file.is_file():
        labels_df = pd.read_csv(input_csv_file)
        print(labels_df.head())

        columns = labels_df.columns.tolist()
        #print the head of the csv file with labels
        print(f"Columns in the input CSV file: {columns}")

# Columns in the CSV file: ['fName', 'width', 'height', 'x_tl', 'y_tl', 'x_br', 'y_br', 'xc', 'yc', 'bbox_w', 'bbox_h', 'target', 'gender']

#    fName                                      width  height  x_tl  y_tl  x_br  y_br xc        yc          bbox_w    bbox_h    target   gender
# 0  00c62160-0d12-40e5-a27e-a70e8a4f919d.jpg    729    1500    98   603   680  1140  0.533608  0.581000  0.798354  0.358000  koreicus  unknown
# 1  0225ba38-55cf-4d4b-a417-8a6e278af61f.jpg    768    1024   334   470   412   559  0.485677  0.502441  0.101562  0.086914  koreicus  unknown
# 2  02aa87df-7c9c-41b4-92db-de44b8864930.jpg   1024    1365   337  1002   628  1212  0.471191  0.810989  0.284180  0.153846  koreicus  unknown
# 3  04d8e86f-01d9-41d5-828f-6650c013cdf8.jpg   1800    4000   639  1843   927  2164  0.435000  0.500875  0.160000  0.080250  koreicus  unknown
# 4  04e05fca-7562-4841-873c-19bf2e09c5c7.jpg    720    1600    91   461   450   898  0.375694  0.424687  0.498611  0.273125  koreicus  unknown

    # Create a new DataFrame to match Roboflow requirements
    # Tensorflow Object Detection CSV
    output_df = pd.DataFrame()

    # Map input columns to output columns
    output_df["filename"] = labels_df["fName"]
    output_df["width"] = labels_df["width"]
    output_df["height"] = labels_df["height"]
    output_df["class"] = labels_df["target"]
    output_df["xmin"] = labels_df["x_tl"]
    output_df["ymin"] = labels_df["y_tl"]
    output_df["xmax"] = labels_df["x_br"]
    output_df["ymax"] = labels_df["y_br"]

    # Check created dataframe 
    print(output_df.head())

    columns = output_df.columns.tolist()
    #print the head of the csv file with labels
    print(f"Columns in the output CSV file: {columns}")



    # Define an output header
    output_header = ["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]

    # # creates empty csv file for created dataframe
    # # then write all the desired information into it
    # output_csv_file_name = "koreicus.csv" 
    # destinationPath = os.path.join(root_csv_file_path, output_csv_file_name)
    # with open(destinationPath, 'w') as f:
    #     f.write(output_header)
    #     f.close()

    # # loading the created CSV with annotations to dataframe
    # input_csv_file = Path(input_csv_file_path)
    # if input_csv_file.is_file():
    #     labels_df = pd.read_csv(input_csv_file_path)
    #     #print(labels_df.head())

    #     columns = labels_df.columns.tolist()
    #     #print the head of the csv file with labels
    #     #print(f"Columns in the CSV file: {columns}")

    # # Save the transformed DataFrame to a new CSV file, including the header
    # output_df.to_csv(koreicus_rbf.csv, index = False) 

    # print (f"Transformed csv file save to {koreicus_rbf.csv}")
   
# filename	        width	height	class	    xmin	ymin	xmax	ymax
# train_00358.jpeg	768	    1024	culex	    234	    246	    589	    573
# train_00359.jpeg	1818	1819	albopictus	681	    668	    1012	970
# train_00360.jpeg	4000	3000	culex	    1420	511	    3699	2449
