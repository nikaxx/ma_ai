# finding bounding boxes fromoriginal goldQ photos 
# that are listed in database
# tigaserver_app_iascore
# x_tl, y_tl, x_brm y_br: bbox coordinates
# python find_bboxes_goldq.py from a comand line

import os
import csv
from pathlib import Path
import shutil

#from dbConnect import dbConnect
import pandas as pd

#dbConn = dbConnect.connect()
# df_photo = pd.read_sql('''select * from tigaserver_app_photo''', dbConn)
# df_photo['imgRef'] = df_photo.photo.apply(lambda x: x.split('/')[-1].split('.')[0])
# df_iascore = pd.read_sql('''select * from tigaserver_app_iascore''', dbConn)

# dbConnect.disconnect(dbConn)

# path to dataset from the app
root_dataset = "/home/webuser/webapps/tigaserver/media" #ma server

# path to destination temp folder in ma server
dst_ma_folder = Path("/home/mfalk/temp_golq_originals/")

# path to csv file with list of all desired images
# checking if the file exists
csv_file_name = "results_ma.csv"

# path to dataset
local_root_dataset = "/home/monika/Documents/datasets/datasets_for_manipulations/goldQ_2023/goldQ_2023_analitics/"

list_of_filenames = []

my_csv_file_path = os.path.join(local_root_dataset, csv_file_name)
my_csv_file = Path(my_csv_file_path)
if my_csv_file.is_file():
    with open(my_csv_file, 'r', encoding="utf-8") as f:
        csv_reader = csv.reader(f, delimiter=',')
        line_count = 0
        for row in csv_reader:
            if line_count == 0:
                print(f'Column names are {", ".join(row)}')
                line_count += 1
            else:
                image_filename = row[0]
                list_of_filenames.append(image_filename)
                #print(f'\t{image_filename} belongs to {row[1]} class, and bounding box dimensions are: {row[2]}, {row[3]}, {row[4]}, {row[5]}.')
                line_count += 1
        print(f'Processed {line_count} lines.')
        f.close()

all_images_to_find_bboxes = len(list_of_filenames)
#print(all_images_to_find_bboxes)

# counter for correctly recognized images
counter = 0
null_bboxes_counter = 0
rows = []

for image_file_name in list_of_filenames:
    try:
        # find id of an image by image file name
        photo_id_number = 1
        raw_image_file_name = "tigapics/fffee184-69c1-4e3d-8dfa-3060ae571dae.jpg"
        # photo_id_number = df_photo.loc[df_photo.imgRef == image_file_name.split('.')[0]].id.item()
        # raw_image_file_name = df_photo.loc[df_photo.imgRef == image_file_name.split('.')[0]].photo.item()
        if (photo_id_number):
            # find correct row in df_iascore    
            #df_row_bbox = df_iascore[df_iascore.photo_id == photo_id_number]

            # find correct bboxes coordinates
            # x_tl = df_row_bbox.x_tl.item()
            # x_br = df_row_bbox.x_br.item()
            # y_tl = df_row_bbox.y_tl.item()
            # y_br = df_row_bbox.y_br.item()
            x_tl, y_tl, x_br, y_br = [329, 963, 544, 1372]
            row = [image_file_name, x_tl, x_br, y_tl, y_br, photo_id_number, raw_image_file_name]
            rows.append(row)
            #print(f'Found bbox for file {image_file_name}: {x_tl}, {y_tl}, {x_br}, {y_br}')
            counter += 1
        else:
            null_bboxes_counter += 1
            print(f"Bbox for file {image_file_name} not found!!!")

    except Exception as e:
        print(f'Unable to process row corresponding to image name: {image_file_name}!')
        print(f'Exception: {e}!')

print(f'Correctly found bboxes: {counter} from {all_images_to_find_bboxes} images, which gives us {null_bboxes_counter} bboxes not found.')

print(len(rows))

# prepare new csv file with x_tl, x_br, y_tl, y_br, photo id, original name, preprocesed name

# create a csv file to write results of database reading
# checking if the file exists
csv_file_name = "info_database.csv"
destinationPath = os.path.join(local_root_dataset, csv_file_name)
my_csv_file = Path(destinationPath)
if not my_csv_file.is_file():
    with open(destinationPath, 'w', encoding="utf-8") as f:
        f.close()

header = ["image_file_name", "x_tl", "x_br", "y_tl", "y_br", "photo_id_number", "raw_image_file_name"]
# create columns in csv files
if os.path.getsize(my_csv_file) == 0:
    with open(my_csv_file, "w", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        try:
            for row in rows:
                wr.writerow(row)
        except Exception as e:
            print(f'Unable to process row: {row}!')
            print(f'Exception: {e}!')
