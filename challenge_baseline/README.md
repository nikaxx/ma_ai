# YOLOv5 baseline for the Mosquito Alert AI Challenge 2023

The [training notebook](yolov5_baseline_training.ipynb) uses the settings saved in [best_exp11.pt](../models/best_exp11.pt), the YOLOv5s model released to participants.

We trained the model on a remote server. Before training locally, update the two file paths in the notebook. In [mosquitos_gold_v6.yaml](../config_yaml_files/mosquitos_gold_v6.yaml), set `path` to your dataset folder.

To run the trained model on new images, see the [AIcrowd notebook](https://www.aicrowd.com/showcase/mosquitoalert-yolov5-baseline-submission).
