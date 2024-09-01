import splitfolders

# pip install split-folders

#### input dataset that want to split
input_folder = '/home/monika/datasets_not_sync/datasets_for_manipulations/dataset_for_David/mosquito_comp_vision/'  

output_folder= '/home/monika/datasets_not_sync/datasets_for_manipulations/dataset_for_David/mosquito_comp_vision/v1/'
# train/val/test
splitfolders.ratio(input_folder, output=output_folder, seed=1337, ratio=(.8, 0.1, 0.1)) 
#rename val folder into valid