import fiftyone as fo
name = "ma_and_internet_split"
dataset_dir = "/home/monika/datasets_not_sync/datasets_for_manipulations/goldQ_2023_v2/ma_and_internet_split/"

# The splits to load
splits = ["train", "val"]

# Load the dataset, using tags to mark the samples in each split
dataset = fo.Dataset(name)
for split in splits:
    dataset.add_dir(
        dataset_dir=dataset_dir,
        dataset_type=fo.types.YOLOv5Dataset,
        split=split,
        tags=split
)

# View summary info about the dataset
print(dataset)

# Print the first few samples in the dataset
print(dataset.head())



import fiftyone as fo

# The directory containing the dataset to import
dataset_dir = "/home/monika/ma_and_internet_split/"


# The type of the dataset being imported
dataset_type = fo.types.YOLOv5Dataset  # for example

# Import the dataset
dataset = fo.Dataset.from_dir(
    dataset_dir=dataset_dir,
    dataset_type=dataset_type,
)

dataset = fo.Dataset.from_dir(
    dataset_type=fo.types.YOLOv5Dataset, 
    data_path="/home/monika/ma_and_internet_split/images",
    dataset_dir="/home/monika/ma_and_internet_split/",
    yaml_path="/home/monika/ma_and_internet_split/dataset.yaml",
    split="train",
    tags=split
)







import fiftyone as fo
name = "ma_and_internet_split"
dataset_dir = "/home/monika/datasets_not_sync/datasets_for_manipulations/goldQ_2023_v2/ma_and_internet_split/"

# The splits to load
splits = ["train", "val"]

# Load the dataset, using tags to mark the samples in each split
dataset = fo.Dataset.from_dir(name)
for split in splits:
    dataset.add_dir(
        dataset_dir=dataset_dir,
        dataset_type=fo.types.YOLOv5Dataset,
        split=split,
        tags=split
        )

# View summary info about the dataset
print(dataset)

# Print the first few samples in the dataset
print(dataset.head())