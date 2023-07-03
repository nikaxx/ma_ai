# Script for testing isInsect model
# against test dataset
# comparing if images is claffified as insect 
# with image that has a bounding box 
# we assume that if image has a bounding box 
# there is an insect in the image
# corresponding label file
# create new csv file as output
# containing: 
#"image_name", "isInsect_groundTruth", "isInsect_predicted", "corr_rec_isInsect"

import torch
import os
from pathlib import Path
import csv
from timeit import default_timer as timer
from torchvision import transforms
import pandas as pd
import numpy as np
import torchvision
try:
    from PIL import Image, ExifTags, ImageOps
except ImportError:
    import Image


isInsect_model_path = "/home/monika/Documents/PythonProjects/yolov5/output/models/aima_nn/isInsect_20220303.pth"
cropper_model_path = "/home/monika/Documents/PythonProjects/yolov5/output/models/aima_nn/cropper.pth"

# path to dataset
root_dataset = root_dataset = "/home/monika/datasets_not_sync/datasets_for_manipulations/benchmarks/prodTest1/"

# path to transformed images
root_images = root_dataset + "images"

# PIL library exif checking and correcting orientation
# is Insect is using PIL to open image 
def imgOpen(imgPth):

    pilImg = Image.open(imgPth).convert('RGB')

    img_exif = pilImg.getexif()
    orientation = 0
    if img_exif is not None:
        for key, val in img_exif.items():
            if key in ExifTags.TAGS and key == 274:
                orientation = val
    if orientation > 1:
        pilImg = ImageOps.exif_transpose(pilImg)

    return pilImg

def bbox2tlbr(bbox):
    return [(bbox[0], bbox[1]), (bbox[2], bbox[3])]

# isInsect model to make a binary classification
_rawNorm = ([0.61800831, 0.57129184, 0.52785762], [0.07639834, 0.08574163, 0.09442848])

class isInsect():

    def __init__(self):

        self.model = torch.load(isInsect_model_path, map_location = 'cpu')
        self.model.eval()

        self.transform =  transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            #transforms.Normalize(mean = _rawNorm[0], std = _rawNorm[1])
            transforms.Normalize(mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225])
        ])

    def infer(self, imgPath):

        input = self.transform(imgOpen('%s/%s' %(root_images, imgPath)))[None, :]
        with torch.no_grad:
            output = self.model(input)
            scores = torch.nn.functional.softmax(output, dim = 1).numpy()
        return scores


class Cropper():

    def __init__(self):

        self.model = torch.load(cropper_model_path, map_location = 'cpu')
        self.model.eval()
        print(self.model.GeneralizedRCNNTransform)

    def infer(self, imgPath):
        
        image = transforms.ToTensor()(imgOpen('%s/%s' %(root_images, imgPath)))
        bbox = [(0, 0), (0, 0)]
        # with torch.no_grad:
        out = self.model([image])
        # if len(out['boxes']):
        #     scores = out['scores'].detach().numpy()
        #     boxes = np.round(out['boxes'].numpy(), 0).astype(int)
        #     bbox = bbox2tlbr(boxes[np.argmax(scores)])
        return bbox

