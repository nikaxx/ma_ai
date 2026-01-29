import splitfolders

# pip install split-folders

#### input dataset that want to split
input_folder = '/path/input_folder/'  

output_folder= '/path/output_folder/'
# train/val/test
splitfolders.ratio(input_folder, output=output_folder, seed=1337, ratio=(.8, 0.1, 0.1)) 
#rename val folder into valid