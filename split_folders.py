import splitfolders

#### input dataset that want to split
input_folder = '/home/monika/datasets_not_sync/datasets_for_manipulations/goldQ_2023_v3/ma_and_internet_bckg/'  

output_folder= '/home/monika/datasets_not_sync/datasets_for_manipulations/goldQ_2023_v3/ma_and_internet_bckg_v1/'
# train/val/test
splitfolders.ratio(input_folder, output=output_folder, seed=1337, ratio=(.9, 0.1, .0)) 
#rename val folder into valid