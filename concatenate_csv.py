# Script for concatenating csvs
# one with file name and class
# second with info taken from
# database
# create new csv file as output
# containing: 
# "cropped_image_name", "class", "x_tl", "y_tl", "x_br", "y_br",
# "photo_id_number", "raw_image_file_name"

import os
import csv
from pathlib import Path
import pandas as pd
import argparse

# path to dataset
parser = argparse.ArgumentParser()
parser.add_argument("root_dataset", help="Path to dataset folder")
args = parser.parse_args()
root_dataset = args.root_dataset
print(f'Root dataset path: {root_dataset}')

# path to csv file with list of all desired images
# checking if the file exists
results_ma_file_name = "ma_info_all.csv"

# path to csv file with list of all desired images
# checking if the file exists
info_database_file_name = "info_database.csv"

# loading results_ma.csv to dataframe
results_ma_file_path = os.path.join(root_dataset, results_ma_file_name)
results_ma_csv_file = Path(results_ma_file_path)
if results_ma_csv_file.is_file():
   results_ma_df = pd.read_csv(results_ma_file_path)

# loading info_database.csv to dataframe
info_database_file_path = os.path.join(root_dataset, info_database_file_name)
info_database_csv_file = Path(info_database_file_path)
if info_database_csv_file.is_file():
   info_database_df = pd.read_csv(info_database_file_path)

# drop empty columns in results_ma.csv
# "x_tl", "x_br", "y_tl", "y_br"
results_ma_df = results_ma_df.drop(["x_tl", "x_br", "y_tl", "y_br"], axis=1)

print(f'Shape of {results_ma_file_name}: {results_ma_df.shape}')
print(f'Shape of {info_database_file_name}: {info_database_df.shape}')

# new dataframe with values of two csv's
# concatenated by image_file_name from info_database.csv
# and image_name from results_ma.csv
ma_info_all_df = pd.merge(info_database_df, results_ma_df, left_on='image_file_name', right_on='image_name')
print(f'Shape of ma_info_all_df: {ma_info_all_df.shape}')

# checking new created dataframe
#print(ma_info_all_df.head())
my_list = ma_info_all_df.columns.values.tolist()
#print(my_list)

# checking if image_file_name column and image_name are the same
#print(ma_info_all_df['image_file_name'].equals(ma_info_all_df['image_name'])) 
#print(ma_info_all_df[['image_file_name', 'image_name']].head())

# deleting image_name column
ma_info_all_df = ma_info_all_df.drop(["image_name"], axis=1)
#print(ma_info_all_df.head())

print(ma_info_all_df.columns.values)

# renaming image_file_name to cropped_image_name
ma_info_all_df.rename(columns={"image_file_name":"cropped_image_name"}, inplace=True)
# After renaming the columns
#print("\nAfter modifying first column:\n", ma_info_all_df.columns.values)

#moving class cloumn to second position
ma_info_all_df = ma_info_all_df[['cropped_image_name', 'class', 'x_tl', 'y_tl', 'x_br', 'y_br', 'photo_id_number', 'raw_image_file_name']]
print(ma_info_all_df.columns.values)
print(f'Shape of ma_info_all_df: {ma_info_all_df.shape}')

# create a csv file to write results of files concatenating
# checking if the file exists
csv_file_name = "ma_info_all.csv"
destinationPath = root_dataset + "/" + csv_file_name
my_csv_file = Path(destinationPath)
if not my_csv_file.is_file():
    with open(destinationPath, 'w', encoding="utf-8") as f:
        ma_info_all_df.to_csv(f, encoding='utf-8', index=False)
        f.close()
